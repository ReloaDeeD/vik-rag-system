import hashlib
import os
import sqlite3
import sys
import re
import argparse
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from document_parser import parse_document, ParsedBlock

DB_PATH = Path("data/metadata.db")
CHROMA_PATH = Path("data/chroma")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")  # должна совпадать с search_engine.py
ALLOWED = {".txt", ".md", ".pdf", ".docx"} 

def _split_long(text: str, max_size: int) -> list[str]:
    """Режет длинный пункт по границам предложений (без обрыва слов)."""
    sentences = re.split(r"(?<=\w{3}[.!?;:])\s+(?=[А-ЯЁA-Z•«\"(\d])", text)  # не режем после «г.», «п.», «ст.» и перед «№»
    parts, cur = [], ""
    for s in sentences:
        while len(s) > max_size:  # «предложение» длиннее лимита
            cut = s.rfind(" ", 0, max_size)
            cut = cut if cut > 0 else max_size
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(s[:cut])
            s = s[cut:].lstrip()
        if cur and len(cur) + 1 + len(s) > max_size:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        parts.append(cur)
    return parts


def _page_of(locator: str):
    """Номер страницы из локатора PDF («стр. 24», «стр. 5, п. 3.1»); для остальных форматов None."""
    m = re.match(r"стр\.\s*(\d+)", locator)
    return int(m.group(1)) if m else None


def chunk_blocks(blocks: list[ParsedBlock], min_size: int = 150, max_size: int = 600) -> list[tuple[str, str]]:
    """Пункт = чанк. Длинные пункты режутся по предложениям, короткие (<min_size) склеиваются в пределах страницы.
    max_size=600 символов: эмбеддинг-модель MiniLM видит ~128 токенов, длиннее она обрезает."""
    pieces = []
    for b in blocks:
        parts = _split_long(b.text, max_size) if len(b.text) > max_size else [b.text]
        for k, p in enumerate(parts, 1):
            loc = b.locator if len(parts) == 1 else f"{b.locator} (часть {k}/{len(parts)})"
            pieces.append((p, loc))

    chunks, buf_t, buf_l = [], [], []

    def flush():
        if buf_t:
            loc = buf_l[0] if len(buf_l) == 1 else f"{buf_l[0]} – {buf_l[-1]}"
            chunks.append(("\n\n".join(buf_t), loc))
            buf_t.clear()
            buf_l.clear()

    for text, loc in pieces:
        # Короткие блоки разных страниц не склеиваем: иначе контакты со страницы 24 попадают в чанк про страницу 23
        if buf_t and _page_of(loc) != _page_of(buf_l[-1]):
            flush()
        if buf_t and sum(len(t) for t in buf_t) + len(text) > max_size:
            flush()
        buf_t.append(text)
        buf_l.append(loc)
        if sum(len(t) for t in buf_t) >= min_size:
            flush()
    flush()
    return chunks


def connect():
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    sql = sqlite3.connect(DB_PATH)
    
    # Читаем схему из папки sql
    schema_path = Path("sql/schema.sql")
    if schema_path.exists():
        with open(schema_path, "r", encoding="utf-8") as f:
            sql.executescript(f.read())
        sql.commit()
    else:
        print(f"ВНИМАНИЕ: Файл {schema_path} не найден!")
    
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    coll = client.get_or_create_collection("corp_docs", embedding_function=ef)
    return sql, coll

def index_document(path: Path, sql, coll, force: bool = False) -> str:
    file_bytes = path.read_bytes()
    finger = hashlib.sha256(file_bytes).hexdigest()
    cur = sql.cursor()

    if not force:
        row = cur.execute("SELECT id FROM documents WHERE content_hash = ?", (finger,)).fetchone()
        if row:
            return f"{path.name}: без изменений (id {row[0]}), пропускаю"

    old = cur.execute("SELECT id FROM documents WHERE source_path = ?", (str(path),)).fetchone()
    if old:
        old_id = old[0]
        old_chunks = cur.execute("SELECT id FROM chunks WHERE document_id = ?", (old_id,)).fetchall()
        if old_chunks:
            try:
                coll.delete(ids=[f"chunk_{r[0]}" for r in old_chunks])
            except Exception:
                pass
        cur.execute("DELETE FROM chunks WHERE document_id = ?", (old_id,))
        cur.execute("DELETE FROM documents WHERE id = ?", (old_id,))

    try:
        blocks = parse_document(path)
    except Exception as e:
        return f"{path.name}: ОШИБКА - {e}"

    if not blocks:
        return f"{path.name}: пропущен (нет текста)"

    cur.execute(
        "INSERT INTO documents (title, source_path, format, content_hash) VALUES (?, ?, ?, ?)",
        (path.name, str(path), path.suffix.lstrip("."), finger),
    )
    doc_id = cur.lastrowid

    sql_ids, texts, metadatas = [], [], []
    chunks_with_locs = chunk_blocks(blocks)
    
    for i, (chunk_text, locator) in enumerate(chunks_with_locs):
        cur.execute(
            "INSERT INTO chunks (document_id, chunk_index, content, char_count, locator) VALUES (?, ?, ?, ?, ?)",
            (doc_id, i, chunk_text, len(chunk_text), locator),
        )
        chunk_id = cur.lastrowid
        sql_ids.append(chunk_id)
        texts.append(chunk_text)
        metadatas.append({
            "chunk_id": chunk_id, 
            "document_id": doc_id, 
            "chunk_index": i, 
            "title": path.name,
            "locator": locator  
        })

    coll.upsert(
        ids=[f"chunk_{i}" for i in sql_ids],
        documents=texts,
        metadatas=metadatas,
    )
    sql.commit()
    return f"{path.name}: проиндексирован, чанков: {len(sql_ids)}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default="docs")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    target = Path(args.path)
    sql, coll = connect()
    
    if target.is_file():
        files = [target] if target.suffix.lower() in ALLOWED else []
    else:
        files = sorted(p for p in target.iterdir() if p.suffix.lower() in ALLOWED)
        
    for f in files:
        print(index_document(f, sql, coll, force=args.force))
        
    n_docs = sql.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    n_chunks = sql.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"---\nИтого: {n_docs} док., {n_chunks} чанков в SQL; {coll.count()} векторов в ChromaDB")
    sql.close()