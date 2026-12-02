"""Быстрая проверка ПОИСКА без LLM: попадает ли ответ из датасета в чанки, которые получит модель.

python retrieval_eval.py              # итоговые метрики и список промахов
python retrieval_eval.py --verbose    # место первого нужного чанка по каждому вопросу
python retrieval_eval.py --table      # сравнение всех режимов поиска в виде Markdown-таблицы (для README)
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

MODE_NAMES = {
    "bm25": "BM25 (только слова)",
    "vector": "Vector (только смысл)",
    "hybrid": "Hybrid (BM25 + Vector, RRF)",
    "hybrid_rerank": "Hybrid + Cross-Encoder rerank",
}


def chunk_has_answer(expected: str, text: str) -> bool:
    nums = set(re.findall(r"\d+", expected))
    stems = get_stems(expected)
    if nums and len(nums & set(re.findall(r"\d+", text))) / len(nums) < 0.5:
        return False
    if stems:
        return len(stems & get_stems(text)) / len(stems) >= (0.3 if nums else 0.5)
    return bool(nums) or expected.lower() in text.lower()


def evaluate_mode(dataset: list, mode: str, verbose: bool = False) -> dict:
    ranks, misses, sizes, trap_empty, trap_n = [], [], [], 0, 0
    for item in dataset:
        q, exp = item["question"], item.get("expected_answer", "")
        srcs = item.get("expected_sources", [])
        trap = item.get("category") == "ловушка" or not srcs or exp.lower() == "нет ответа"
        hits = se.search(q, mode=mode)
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
        if verbose:
            where = f"место {rank}: {hits[rank - 1].locator}" if rank else "ПРОМАХ"
            print(f"  {'+' if rank else '-'} {q[:60]:60} {where}")
    n = len(ranks)
    rec = lambda k: sum(1 for r in ranks if r and r <= k) / n
    return {
        "n": n, "r1": rec(1), "r3": rec(3), "rk": rec(se.TOP_K_FINAL),
        "mrr": sum(1 / r for r in ranks if r) / n,
        "avg_ctx": sum(sizes) / n, "misses": misses, "trap_empty": trap_empty, "trap_n": trap_n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--table", action="store_true", help="все режимы поиска, вывод в виде Markdown-таблицы")
    ap.add_argument("--mode", default="hybrid_rerank", choices=list(MODE_NAMES))
    args = ap.parse_args()

    with open("eval_dataset.json", encoding="utf-8") as f:
        dataset = json.load(f)
    K = se.TOP_K_FINAL

    if args.table:
        results = {m: evaluate_mode(dataset, m) for m in MODE_NAMES}
        n = results["hybrid_rerank"]["n"]
        print(f"\nВопросов с ответом: {n}; реранкер: {se.RERANK_MODEL}; эмбеддинги: {se.EMBED_MODEL}\n")
        print(f"| Режим поиска | Recall@1 | Recall@3 | Recall@{K} | MRR |")
        print("| :--- | :--- | :--- | :--- | :--- |")
        for m, r in results.items():
            name = f"**{MODE_NAMES[m]}**" if m == "hybrid_rerank" else MODE_NAMES[m]
            fmt = (lambda v: f"**{v:.2f}**") if m == "hybrid_rerank" else (lambda v: f"{v:.2f}")
            print(f"| {name} | {fmt(r['r1'])} | {fmt(r['r3'])} | {fmt(r['rk'])} | {fmt(r['mrr'])} |")
        return

    r = evaluate_mode(dataset, args.mode, args.verbose)
    print(f"\nРежим: {args.mode}; реранкер: {se.RERANK_MODEL}; эмбеддинги: {se.EMBED_MODEL}; глоссарий: {se.USE_GLOSSARY}")
    print(f"Вопросов с ответом: {r['n']}")
    print(f"  Recall@1 = {r['r1']:.2f}   Recall@3 = {r['r3']:.2f}   Recall@{K} (ответ в контексте LLM) = {r['rk']:.2f}   MRR = {r['mrr']:.2f}")
    print(f"  Среднее число чанков в контексте: {r['avg_ctx']:.1f}")
    print(f"Ловушки: поиск вернул пусто в {r['trap_empty']} из {r['trap_n']}")
    if r["misses"]:
        print("\nПромахи (нужного чанка нет в контексте):", *r["misses"], sep="\n  ")


if __name__ == "__main__":
    main()