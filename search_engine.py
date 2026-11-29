"""Гибридный поиск: векторный + BM25 + RRF + re-ranking.
Единая точка входа для generate_answer.py и app.py.
"""
import os
import re
import sqlite3
from dataclasses import dataclass

from sentence_transformers import CrossEncoder

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

# --- Константы ---
# Смена модели эмбеддингов требует пересборки индекса: удалить data\chroma и python indexer.py docs --force
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
# Многоязычный Cross-Encoder (в карточке модели указан русский язык)
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
CHROMA_PATH = "data/chroma"
DB_PATH = "data/metadata.db"
TOP_K_RECALL = int(os.getenv("RAG_TOP_RECALL", "20"))
TOP_K_FUSION = int(os.getenv("RAG_TOP_FUSION", "20"))
TOP_K_FINAL = int(os.getenv("RAG_TOP_FINAL", "5"))
RRF_K = 60
# Порог векторного канала: расстояние Chroma не больше этого значения.
# Проверьте реальные расстояния командой: python check_index.py
# Для MiniLM по умолчанию 0.7; для других моделей расстояния иные, поэтому порог выключен (задайте RAG_VEC_MAX_DIST).
_vmd = os.getenv("RAG_VEC_MAX_DIST")
VEC_MAX_DIST = float(_vmd) if _vmd else (0.7 if "MiniLM" in EMBED_MODEL else None)
# Морфология для BM25 (стемминг Snowball). RAG_BM25_STEM=0 вернёт старую токенизацию.
BM25_STEM = os.getenv("RAG_BM25_STEM", "1") == "1"


def _env_float(name: str):
    v = os.getenv(name)
    return float(v) if v else None


# Очистка выдачи по оценкам Cross-Encoder (у mmarco это логиты, не вероятности). Подбор: python calibrate.py
# RAG_RERANK_GAP: оставлять только чанки не ниже (лучший - GAP). Убирает «соседей», сбивающих LLM.
RERANK_REL_GAP = _env_float("RAG_RERANK_GAP")
# RAG_RERANK_MIN: если даже лучший чанк ниже порога, выдача пуста (вопрос не по документам).
RERANK_MIN_SCORE = _env_float("RAG_RERANK_MIN")

try:
    import snowballstemmer
    _stemmer = snowballstemmer.stemmer("russian")
except ImportError:  # без пакета работает старая токенизация
    _stemmer = None


def _tokenize(text: str) -> list[str]:
    """Слова без пунктуации + стемминг (подозрительном/подозрительные -> одна основа)."""
    if not BM25_STEM or _stemmer is None:
        return text.lower().split()
    return _stemmer.stemWords(re.findall(r"\w+", text.lower()))


# Расширение запроса для поиска: варианты написания и сокращения, которых нет в документах в том виде,
# в каком их пишет пользователь. Ключ — начало слова в нижнем регистре. Список можно дополнять.
GLOSSARY = {
    "комплаенс": "комплайнс compliance",   # в документах встречаются обе кириллические записи и compliance@vk.team
    "комплайнс": "комплаенс compliance",
    "допвыпуск": "дополнительный выпуск",
}
USE_GLOSSARY = os.getenv("RAG_GLOSSARY", "1") == "1"


def expand_query(question: str) -> str:
    """Добавляет к вопросу синонимы из GLOSSARY (для векторного и BM25-поиска; реранкер видит исходный вопрос)."""
    if not USE_GLOSSARY:
        return question
    extra: list[str] = []
    for tok in re.findall(r"\w+", question.lower()):
        for key, add in GLOSSARY.items():
            if tok.startswith(key) and add not in extra:
                extra.append(add)
    return f"{question} {' '.join(extra)}" if extra else question


def _prefilter_vec(hits: list["Hit"]) -> list["Hit"]:
    """Порог векторного канала по расстоянию (если задан)."""
    if VEC_MAX_DIST is None:
        return hits
    return [h for h in hits if h.score >= 1.0 / (1.0 + VEC_MAX_DIST)]


@dataclass
class Hit:
    chunk_id: int
    content: str
    title: str
    chunk_index: int
    score: float
    source: str = ""
    vec_dist: float = -1.0
    locator: str = ""         


# --- Ленивые глобалы ---
_bm25 = None
_bm25_ids = None
_chroma_coll = None
_sql = None


def _load_all():
    global _bm25, _bm25_ids, _chroma_coll, _sql
    if _sql is None:
        # Добавляем check_same_thread=False для совместимости со Streamlit
        _sql = sqlite3.connect(DB_PATH, check_same_thread=False)
    if _chroma_coll is None:
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _chroma_coll = client.get_or_create_collection("corp_docs", embedding_function=ef)
    if _bm25 is None:
        rows = _sql.execute("SELECT id, content FROM chunks").fetchall()
        _bm25_ids = [r[0] for r in rows]
        tokenized = [_tokenize(r[1]) for r in rows]
        _bm25 = BM25Okapi(tokenized)


def _vector_search(question: str, top_k: int) -> list[Hit]:
    result = _chroma_coll.query(query_texts=[question], n_results=top_k)
    hits = []
    if not result["documents"] or not result["documents"][0]:
        return hits
        
    for doc, dist, meta in zip(
        result["documents"][0], result["distances"][0], result["metadatas"][0]
    ):
        if meta is None:  # <-- ЗАЩИТА: если метаданных нет, пропускаем
            continue
            
        hits.append(
            Hit(
                chunk_id=meta.get("chunk_id", 0),
                content=doc,
                title=meta.get("title", "Unknown"),
                chunk_index=meta.get("chunk_index", 0),
                score=1.0 / (1.0 + dist),
                source="vector",
                vec_dist=dist,
                locator=meta.get("locator", ""),
            )
        )
    return hits


def _bm25_search(question: str, top_k: int) -> list[Hit]:
    tokens = _tokenize(question)
    scores = _bm25.get_scores(tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    hits = []
    for idx in ranked:
        chunk_id = _bm25_ids[idx]
        row = _sql.execute(
            "SELECT c.content, c.chunk_index, d.title, c.locator "
            "FROM chunks c "
            "JOIN documents d ON c.document_id = d.id "
            "WHERE c.id = ?",
            (chunk_id,),
        ).fetchone()
        if row:
            hits.append(
                Hit(
                    chunk_id=chunk_id,
                    content=row[0],
                    title=row[2],
                    chunk_index=row[1],
                    score=float(scores[idx]),
                    source="bm25",
                    locator=row[3] or "",       
                )
            )
    return hits


def _rrf_fusion(vector_hits: list[Hit], bm25_hits: list[Hit], top_k: int) -> list[Hit]:
    agg: dict[int, Hit] = {}
    for rank, h in enumerate(vector_hits):
        agg[h.chunk_id] = Hit(
            chunk_id=h.chunk_id,
            content=h.content,
            title=h.title,
            chunk_index=h.chunk_index,
            score=1.0 / (RRF_K + rank + 1),
            source="vector",
            vec_dist=h.vec_dist,
            locator=h.locator,                  
        )
    for rank, h in enumerate(bm25_hits):
        if h.chunk_id in agg:
            agg[h.chunk_id].score += 1.0 / (RRF_K + rank + 1)
            agg[h.chunk_id].source = "hybrid"
            if not agg[h.chunk_id].locator:
                agg[h.chunk_id].locator = h.locator   
        else:
            agg[h.chunk_id] = Hit(
                chunk_id=h.chunk_id,
                content=h.content,
                title=h.title,
                chunk_index=h.chunk_index,
                score=1.0 / (RRF_K + rank + 1),
                source="bm25",
                locator=h.locator,              
            )
    return sorted(agg.values(), key=lambda x: x.score, reverse=True)[:top_k]


_cross_encoder = None

def _rerank(question: str, hits: list[Hit], top_k: int) -> list[Hit]:
    """Переранжирование с помощью Cross-Encoder (быстро и точно)."""
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(RERANK_MODEL)
        
    if not hits:
        return []

    pairs = [(question, h.content) for h in hits]
    
    scores = _cross_encoder.predict(pairs)
    
    for h, score in zip(hits, scores):
        h.score = float(score)
        
    ranked = sorted(hits, key=lambda x: x.score, reverse=True)
    
    for h in ranked:
        h.source = "rerank-cross-encoder"

    if RERANK_MIN_SCORE is not None and ranked[0].score < RERANK_MIN_SCORE:
        return []
    if RERANK_REL_GAP is not None:
        ranked = [h for h in ranked if h.score >= ranked[0].score - RERANK_REL_GAP]
    return ranked[:top_k]


def search(question: str, mode: str = "hybrid_rerank") -> list[Hit]:
    """
    Универсальная точка входа для поиска.
    Режимы:
    - "vector": только векторный поиск
    - "bm25": только BM25
    - "hybrid": векторный + BM25 + RRF
    - "hybrid_rerank": векторный + BM25 + RRF + переранжирование Cross-Encoder (по умолчанию)
    """
    _load_all()
    q = expand_query(question)  # для каналов поиска; реранкер получает исходный вопрос

    if mode == "vector":
        return _vector_search(q, TOP_K_FINAL)

    if mode == "bm25":
        return _bm25_search(q, TOP_K_FINAL)

    v = _prefilter_vec(_vector_search(q, TOP_K_RECALL))
    b = [h for h in _bm25_search(q, TOP_K_RECALL) if h.score > 0.0]
    if not v and not b:
        return []
    if mode == "hybrid":
        return _rrf_fusion(v, b, TOP_K_FINAL)
    fused = _rrf_fusion(v, b, TOP_K_FUSION)
    return _rerank(question, fused, TOP_K_FINAL)


# Оставляем для обратной совместимости со старым кодом (app.py, generate_answer.py)
def hybrid_search(question: str) -> list[Hit]:
    return search(question, mode="hybrid_rerank")