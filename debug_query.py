"""Где теряется нужный чанк? Запуск:
python debug_query.py "вопрос" "подстрока из нужного чанка"
Показывает место целевого чанка в векторном поиске, BM25, после RRF и оценки реранкера.
"""
import sys

import search_engine as se

if len(sys.argv) < 2:
    sys.exit('Использование: python debug_query.py "вопрос" "подстрока из нужного чанка"')

q = sys.argv[1]
needle = sys.argv[2].lower() if len(sys.argv) > 2 else ""

se._load_all()
qx = se.expand_query(q)
v = se._vector_search(qx, se.TOP_K_RECALL)
b = se._bm25_search(qx, se.TOP_K_RECALL)


def is_target(h) -> bool:
    return bool(needle) and needle in h.content.lower()


def where(hits, name):
    for i, h in enumerate(hits, 1):
        if is_target(h):
            print(f"  {name}: целевой чанк на месте {i} из {len(hits)}")
            return
    print(f"  {name}: целевого чанка НЕТ в топ-{len(hits)}")


print(f"Вопрос: {q}")
print(f"Ищем чанк, содержащий: {needle!r}")
if qx != q:
    print(f"Запрос для поиска (с глоссарием): {qx!r}")
print(f"Параметры: RECALL={se.TOP_K_RECALL}, FUSION={se.TOP_K_FUSION}, FINAL={se.TOP_K_FINAL}\n")

where(v, "вектор ")
where(b, "BM25   ")

v_ok = se._prefilter_vec(v)
b_ok = [h for h in b if h.score > 0.0]
print(f"  после порога: вектор {len(v_ok)} из {len(v)}, BM25 {len(b_ok)} из {len(b)}")

fused = se._rrf_fusion(v_ok, b_ok, se.TOP_K_FUSION)
where(fused, "после RRF")

if not fused:
    sys.exit("\nКандидатов нет: реранкеру нечего ранжировать.")

ranked = se._rerank(q, fused, len(fused))
print("\nРеранкер (все кандидаты, лучший сверху; в LLM пойдут первые %d):" % se.TOP_K_FINAL)
for i, h in enumerate(ranked, 1):
    mark = "   <== ЦЕЛЬ" if is_target(h) else ""
    cut = "  --" if i == se.TOP_K_FINAL else ""
    print(f"{i:2} {h.score:7.2f}  {h.title[:22]:22} {h.locator[:22]:22} {h.content[:55]!r}{mark}")
    if cut:
        print("   " + "-" * 20 + " граница контекста LLM " + "-" * 20)