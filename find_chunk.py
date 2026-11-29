"""Есть ли текст в индексе? Запуск: python find_chunk.py Багудин
Показывает документ, место и кусок текста вокруг совпадения (регистр не важен).
Нет совпадений -> текст потерян при разборе документа (парсер/чанкер), а не поиском."""
import sqlite3
import sys

if len(sys.argv) < 2:
    sys.exit("Использование: python find_chunk.py подстрока")
needle = " ".join(sys.argv[1:]).lower()

sql = sqlite3.connect("data/metadata.db")
rows = sql.execute(
    "SELECT d.title, c.chunk_index, c.locator, c.content FROM chunks c "
    "JOIN documents d ON d.id = c.document_id ORDER BY d.title, c.chunk_index"
).fetchall()
sql.close()

found = 0
for title, idx, loc, content in rows:
    pos = content.lower().find(needle)
    if pos >= 0:
        found += 1
        frag = content[max(0, pos - 80): pos + len(needle) + 80].replace("\n", " ")
        print(f"[{title}] чанк #{idx}, {loc}\n    …{frag}…\n")
print(f"Совпадений: {found} (всего чанков в индексе: {len(rows)})")
if not found:
    print("В индексе этого текста нет: проверьте парсер (document_parser.py) для этого документа.")