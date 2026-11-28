import hashlib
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
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
ALLOWED = {".txt", ".md", ".pdf", ".docx"} 

def chunk_blocks(blocks: list[ParsedBlock], min_size: int = 150, max_size: int = 400) -> list[tuple[str, str]]:
    chunks = []
    buf_texts, buf_locs = [], []

    def flush():
        if buf_texts:
            text = "\n\n".join(buf_texts)
            loc = buf_locs[0] if len(buf_locs) == 1 else f"{buf_locs[0]} – {buf_locs[-1]}"
            chunks.append((text, loc))
            buf_texts.clear()
            buf_locs.clear()

    for b in blocks:
        if len(b.text) >= 200:  # <-- КЛЮЧЕВОЕ: блоки >=200 символов идут отдельным чанком
            flush()
            chunks.append((b.text, b.locator))
        else:
            if sum(len(t) for t in buf_texts) + len(b.text) > max_size:
                flush()
            buf_texts.append(b.text)
            buf_locs.append(b.locator)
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