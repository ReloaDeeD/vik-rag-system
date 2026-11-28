"""Диагностика индекса и поиска. Запуск: python check_index.py
1) список чанков в БД (проверка, что индекс собран текущим indexer.py и нет дублей);
2) расстояния векторного канала (для подбора VEC_MAX_DIST);
3) что реально попадает в контекст LLM.
"""
import sqlite3

from search_engine import _load_all, _vector_search, search, VEC_MAX_DIST

sql = sqlite3.connect("data/metadata.db")
print("=== Чанки в БД ===")
for title, idx, loc, n, text in sql.execute(
    "SELECT d.title, c.chunk_index, c.locator, length(c.content), substr(c.content,1,45) "
    "FROM chunks c JOIN documents d ON d.id=c.document_id ORDER BY d.title, c.chunk_index"
):
    print(f"{title:28} #{idx:<2} {loc:30} {n:4} симв.  {text!r}")
print("\nДокументы:", sql.execute("SELECT id, title, source_path FROM documents").fetchall())
sql.close()

_load_all()
QUESTIONS = [
    "как часто менять пароль?", "что делать при подозрительном письме?", "когда обед?",
    "какая у нас зарплата?", "оскваондвеф",
]
print(f"\n=== Расстояния вектора (порог сейчас {VEC_MAX_DIST}) ===")
for q in QUESTIONS:
    print(f"{q:40} {[round(h.vec_dist, 2) for h in _vector_search(q, 5)]}")

print("\n=== Итоговая выдача search() ===")
for q in QUESTIONS:
    print(q)
    for h in search(q):
        print(f"   score={h.score:8.4f} {h.title} {h.locator}: {h.content[:55]!r}")