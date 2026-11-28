"""Подбор RAG_RERANK_GAP и RAG_RERANK_MIN по eval_dataset.json.
Запуск: python calibrate.py

Для вопросов с ответом: какие чанки содержат ответ и насколько они ниже лучшего чанка в выдаче реранкера.
Для ловушек: оценка лучшего чанка (его должен отсечь порог RAG_RERANK_MIN).
"""
import json
import math
import re

import search_engine as se
from evaluate import get_stems


def chunk_has_answer(expected: str, text: str) -> bool:
    """Строгая проверка: чанк содержит ответ (число из эталона + основы слов; для коротких эталонов вроде Win+L — подстрока)."""
    nums = set(re.findall(r"\d+", expected))
    stems = get_stems(expected)
    if nums and not (nums & set(re.findall(r"\d+", text))):
        return False
    if stems:
        return len(stems & get_stems(text)) / len(stems) >= (0.3 if nums else 0.7)
    return bool(nums) or expected.lower() in text.lower()

se.RERANK_REL_GAP = None   # смотрим сырые оценки
se.RERANK_MIN_SCORE = None

with open("eval_dataset.json", encoding="utf-8") as f:
    dataset = json.load(f)

need_gaps, best_rel, traps, misses = [], [], [], []
print("score — оценка Cross-Encoder; * — чанк содержит ответ\n")
for item in dataset:
    q, exp, cat = item["question"], item.get("expected_answer", ""), item.get("category", "")
    trap = cat == "ловушка" or not exp or exp.lower() == "нет ответа"
    hits = se.search(q, mode="hybrid_rerank")
    flags = [(not trap) and chunk_has_answer(exp, h.content) for h in hits]
    line = "  ".join(f"{h.score:6.2f}{'*' if r else ' '}" for h, r in zip(hits, flags))
    print(f"[{'ловушка' if trap else 'вопрос '}] {q[:45]:45} {line}")
    if not hits:
        continue
    if trap:
        traps.append((hits[0].score, q))
    elif any(flags):
        rel_scores = [h.score for h, r in zip(hits, flags) if r]
        need_gaps.append((hits[0].score - min(rel_scores), q))
        best_rel.append((max(rel_scores), q))
    else:
        misses.append(q)

print("\n=== Итог ===")
if misses:
    print("Ответа нет ни в одном найденном чанке (промах поиска):", *misses, sep="\n  ")
if need_gaps:
    print("\nСамые большие разрывы «лучший чанк в выдаче − нужный чанк» (проверьте глазами, нужный ли это чанк):")
    for g, q in sorted(need_gaps, reverse=True)[:6]:
        print(f"  {g:5.2f}  {q}")
    worst = max(need_gaps)
    print(f"Минимальный GAP, при котором все нужные чанки сохраняются: {worst[0]:.2f}")
if best_rel and traps:
    lo = min(best_rel)
    hi = max(traps)
    print(f"\nХудший «лучший нужный чанк»: {lo[0]:.2f}  ({lo[1]})")
    print(f"Лучший чанк на ловушках, максимум: {hi[0]:.2f}  ({hi[1]})")
    if hi[0] < lo[0]:
        print(f"Рекомендуемый RAG_RERANK_MIN ≈ {(hi[0] + lo[0]) / 2:.2f}")
    else:
        print("Диапазоны пересекаются: порог RAG_RERANK_MIN всё не разделит, оставьте его выключенным.")
print("\nПрименить (PowerShell): $env:RAG_RERANK_GAP=\"...\"; $env:RAG_RERANK_MIN=\"...\"")