"""Сравнение вариантов RAG_PROMPT на eval_dataset.json: меняется ТОЛЬКО промпт, поиск и модель одинаковы.

python ab_prompt.py                              # все варианты
python ab_prompt.py --variants current soft      # выбранные
python ab_prompt.py --limit 15                   # первые 15 вопросов (быстрее)
Модель: $env:RAG_MODEL="qwen2.5:7b"; очистка выдачи: $env:RAG_RERANK_GAP="3"
"""
import argparse
import json
import re

from config import ANSWER_TEMP, MODEL
from evaluate import ask_llm, get_stems, is_refusal, numbers_ok
from prompts import NO_ANSWER, RAG_PROMPTS, build_context
from search_engine import search


def answer_ok(expected: str, answer: str) -> bool:
    """Ответ не отказ, содержит числа эталона и основы его слов (для коротких эталонов — подстроку)."""
    if is_refusal(answer) or not numbers_ok(expected, answer):
        return False
    stems = get_stems(expected)
    if stems:
        return len(stems & get_stems(answer)) / len(stems) >= 0.3
    return bool(re.findall(r"\d+", expected)) or expected.lower() in answer.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(RAG_PROMPTS))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with open("eval_dataset.json", encoding="utf-8") as f:
        dataset = json.load(f)
    if args.limit:
        dataset = dataset[:args.limit]
    print(f"Модель: {MODEL}. Варианты: {args.variants}. Вопросов: {len(dataset)}\n")

    stats = {v: {"ans_ok": 0, "ans_n": 0, "refused": 0, "trap_ok": 0, "trap_n": 0} for v in args.variants}
    for item in dataset:
        q, exp, cat = item["question"], item.get("expected_answer", ""), item.get("category", "")
        trap = cat == "ловушка" or not exp or exp.lower() == "нет ответа"
        hits = search(q, mode="hybrid_rerank")
        ctx = build_context(hits)
        marks, fails = [], []
        for v in args.variants:
            ans = ask_llm(RAG_PROMPTS[v].format(history="", context=ctx, question=q), temperature=ANSWER_TEMP) if hits else NO_ANSWER
            st = stats[v]
            if trap:
                ok = is_refusal(ans)
                st["trap_n"] += 1
                st["trap_ok"] += ok
            else:
                ok = answer_ok(exp, ans)
                st["ans_n"] += 1
                st["ans_ok"] += ok
                st["refused"] += is_refusal(ans)
            marks.append("+" if ok else "-")
            if not ok:
                fails.append(f"      {v}: {ans[:90]!r}")
        print(f"[{' '.join(marks)}] {'ловушка' if trap else 'вопрос '} {q}")
        for line in fails:
            print(line)

    print("\n" + "=" * 70)
    print(f"{'вариант':10} {'верных ответов':>16} {'отказов на вопр. с ответом':>28} {'верных отказов (ловушки)':>26}")
    for v, st in stats.items():
        print(f"{v:10} {st['ans_ok']:>5}/{st['ans_n']:<5} ({st['ans_ok'] / max(st['ans_n'], 1):4.0%}) "
              f"{st['refused']:>12}/{st['ans_n']:<5} {st['trap_ok']:>14}/{st['trap_n']}")
    print("=" * 70)


if __name__ == "__main__":
    main()