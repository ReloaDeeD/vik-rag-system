"""Быстрая проверка ПОИСКА без LLM: попадает ли ответ из датасета в чанки, которые получит модель.

python retrieval_eval.py              # итоговые метрики и список промахов
python retrieval_eval.py --verbose    # место первого нужного чанка по каждому вопросу
Сравнение вариантов (каждый запуск занимает меньше минуты):
  $env:RAG_RERANK_MODEL="BAAI/bge-reranker-v2-m3"; python retrieval_eval.py
  $env:RAG_GLOSSARY="0"; python retrieval_eval.py
Чанк считается «нужным», если он из ожидаемого документа и содержит числа/слова эталонного ответа (эвристика).
"""
import argparse
import json
import re

import search_engine as se
from evaluate import get_stems


def chunk_has_answer(expected: str, text: str) -> bool:
    nums = set(re.findall(r"\d+", expected))
    stems = get_stems(expected)
    if nums and len(nums & set(re.findall(r"\d+", text))) / len(nums) < 0.5:
        return False
    if stems:
        return len(stems & get_stems(text)) / len(stems) >= (0.3 if nums else 0.5)
    return bool(nums) or expected.lower() in text.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--mode", default="hybrid_rerank", choices=["vector", "bm25", "hybrid", "hybrid_rerank"])
    args = ap.parse_args()

    with open("eval_dataset.json", encoding="utf-8") as f:
        dataset = json.load(f)

    ranks, misses, sizes, trap_empty, trap_n = [], [], [], 0, 0
    for item in dataset:
        q, exp = item["question"], item.get("expected_answer", "")
        srcs = item.get("expected_sources", [])
        trap = item.get("category") == "ловушка" or not srcs or exp.lower() == "нет ответа"
        hits = se.search(q, mode=args.mode)
        if trap:
            trap_n += 1
            trap_empty += not hits
            continue
        sizes.append(len(hits))
        rank = next((i for i, h in enumerate(hits, 1)
                     if (not srcs or h.title in srcs) and chunk_has_answer(exp, h.content)), None)
        ranks.append(rank)
        if rank is None:
            misses.append(q)
        if args.verbose:
            where = f"место {rank}: {hits[rank - 1].locator}" if rank else "ПРОМАХ"
            print(f"  {'+' if rank else '-'} {q[:60]:60} {where}")

    n = len(ranks)
    rec = lambda k: sum(1 for r in ranks if r and r <= k) / n
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"\nРежим: {args.mode}; реранкер: {se.RERANK_MODEL}; эмбеддинги: {se.EMBED_MODEL}; глоссарий: {se.USE_GLOSSARY}")
    print(f"Вопросов с ответом: {n}")
    print(f"  Recall@1 = {rec(1):.2f}   Recall@3 = {rec(3):.2f}   Recall@{se.TOP_K_FINAL} (ответ в контексте LLM) = {rec(se.TOP_K_FINAL):.2f}   MRR = {mrr:.2f}")
    print(f"  Среднее число чанков в контексте: {sum(sizes) / n:.1f}")
    print(f"Ловушки: поиск вернул пусто в {trap_empty} из {trap_n}")
    if misses:
        print("\nПромахи (нужного чанка нет в контексте):", *misses, sep="\n  ")


if __name__ == "__main__":
    main()