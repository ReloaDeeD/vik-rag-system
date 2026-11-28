"""Оценка качества RAG-системы. Зеркалирует логику app.py."""
import argparse
import json
import re
import urllib.request
import snowballstemmer

from search_engine import search
from prompts import RAG_PROMPT, REWRITE_PROMPT
from config import MODEL, OLLAMA_URL, NUM_CTX, ANSWER_TEMP, REWRITE_TEMP
stemmer = snowballstemmer.stemmer('russian')

FAITHFULNESS_PROMPT = """Оцени, подтверждается ли ответ текстом контекста.
Если ответ содержит фразу "нет ответа", но вопрос ожидает ответа, ставь 0.0.
Если ответ содержит факты (цифры, сроки), которых НЕТ в контексте, ставь 0.0.
Если все факты в ответе есть в контексте, ставь 1.0.
Ответь ТОЛЬКО числом: 1.0 или 0.0.

Контекст: {context}
Вопрос: {question}
Ответ: {answer}
Число:"""

RELEVANCY_PROMPT = """Оцени, отвечает ли ответ на вопрос.
Если ответ содержит фразу "В предоставленных документах нет ответа", но вопрос ожидает ответа, ставь 0.0.
В остальных случаях: если ответ по смыслу решает вопрос (даже если он короткий), ставь 1.0.
Ответь ТОЛЬКО числом: 1.0 или 0.0.

Вопрос: {question}
Ответ: {answer}
Число:"""

def ask_llm(prompt: str, temperature: float = 0.0) -> str:
    payload = json.dumps({
        "model": MODEL, "prompt": prompt, "stream": False,
        "options": {"temperature": temperature, "num_ctx": NUM_CTX},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))["response"].strip()
    except Exception as e:
        print(f"  [Ошибка LLM: {e}]")
        return ""

def parse_score(text: str) -> float:
    match = re.search(r'(0[.,]\d+|1[.,]0*|1|0)', text)
    if match:
        return max(0.0, min(1.0, float(match.group(1).replace(',', '.'))))
    return 0.5

def is_refusal(answer: str) -> bool:
    answer_lower = answer.lower()
    refusals = ['нет ответа', 'нет информации', 'не содержится', 'не могу', 'отсутствует', 'не указано']
    return any(r in answer_lower for r in refusals)

def numbers_ok(expected: str, text: str) -> bool:
    """Все числа из эталона (5, 12, 90, 14:00...) должны быть в тексте: основы слов их не ловят."""
    return all(n in re.findall(r"\d+", text) for n in re.findall(r"\d+", expected))

def get_stems(text: str) -> set:
    words = re.findall(r'\b[а-яёa-z]{4,}\b', text.lower())
    return set(stemmer.stemWords(words))

def evaluate_context_precision(hits, expected_answer: str, category: str) -> float:
    if category == "ловушка" or not expected_answer or expected_answer.lower() == "нет ответа":
        return 1.0 if not hits else 0.0
    if not hits: return 0.0
    if not numbers_ok(expected_answer, " ".join(h.content for h in hits)): return 0.0
    context_text = " ".join([h.content for h in hits])
    expected_stems = get_stems(expected_answer)
    context_stems = get_stems(context_text)
    if not expected_stems: return 1.0
    overlap = len(expected_stems & context_stems)
    return 1.0 if (overlap / len(expected_stems)) >= 0.3 else 0.0

def evaluate_faithfulness(question: str, context: str, answer: str, category: str, expected_answer: str) -> float:
    refusal = is_refusal(answer)
    if category == "ловушка":
        return 1.0 if refusal else 0.0
    if not expected_answer or expected_answer.lower() == "нет ответа":
        return 1.0 if refusal else 0.0
    if refusal:
        return 0.0
    prompt = FAITHFULNESS_PROMPT.format(context=context, question=question, answer=answer)
    return parse_score(ask_llm(prompt))

def evaluate_answer_relevancy(question: str, answer: str, expected_answer: str, category: str) -> float:
    refusal = is_refusal(answer)
    if category == "ловушка":
        return 1.0 if refusal else 0.0
    if not expected_answer or expected_answer.lower() == "нет ответа":
        return 1.0 if refusal else 0.0
    if refusal:
        return 0.0
    if not numbers_ok(expected_answer, answer):
        return 0.0
    expected_stems = get_stems(expected_answer)
    answer_stems = get_stems(answer)
    if expected_stems:
        overlap = len(expected_stems & answer_stems)
        if (overlap / len(expected_stems)) >= 0.3:
            return 1.0
    prompt = RELEVANCY_PROMPT.format(question=question, answer=answer)
    return parse_score(ask_llm(prompt))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="hybrid_rerank", choices=["vector", "bm25", "hybrid", "hybrid_rerank"])
    args = parser.parse_args()

    print(f"Загрузка датасета... Режим поиска: [{args.mode.upper()}]")
    with open("eval_dataset.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"Загружено {len(dataset)} вопросов.\n")

    results = []
    for i, item in enumerate(dataset, 1):
        question = item["question"]
        expected_answer = item.get("expected_answer", "")
        category = item.get("category", "unknown")
        
        print(f"[{i}/{len(dataset)}] {category}: {question}")
        
        # 1. Переписывание запроса (в app.py только при наличии истории)
        rewritten = question  # без истории запрос не переписывается (как в app.py)
        
        # 2. Поиск
        hits = search(rewritten, mode=args.mode)
        
        if not hits:
            answer = "В предоставленных документах нет ответа на этот вопрос."
            context = ""
        else:
            # 3. Контекст с метаданными (как в app.py)
            context = "\n".join(
                f"[{n}] ({h.title}, {h.locator or f'фрагмент {h.chunk_index}'}) {h.content}"
                for n, h in enumerate(hits, start=1)
            )
            # 4. Генерация с температурой 0.2 (как в app.py)
            answer = ask_llm(RAG_PROMPT.format(history="", context=context, question=question), temperature=ANSWER_TEMP)

        faith = evaluate_faithfulness(question, context, answer, category, expected_answer)
        prec = evaluate_context_precision(hits, expected_answer, category)
        rel = evaluate_answer_relevancy(question, answer, expected_answer, category)
        
        results.append({
            "question": question, "category": category, "answer": answer,
            "faithfulness": faith, "context_precision": prec, "answer_relevancy": rel
        })
        
        print(f"  → faith={faith:.2f}, prec={prec:.2f}, rel={rel:.2f}")
        print(f"    ответ: {answer[:100]}...\n")

    avg_faith = sum(r["faithfulness"] for r in results) / len(results)
    avg_prec = sum(r["context_precision"] for r in results) / len(results)
    avg_rel = sum(r["answer_relevancy"] for r in results) / len(results)

    print("=" * 60)
    print(f"ИТОГОВЫЕ МЕТРИКИ [{args.mode.upper()}]:")
    print(f"  Faithfulness:        {avg_faith:.3f}")
    print(f"  Context Precision:   {avg_prec:.3f}")
    print(f"  Answer Relevancy:    {avg_rel:.3f}")
    print("=" * 60)

    with open(f"eval_results_{args.mode}.json", "w", encoding="utf-8") as f:
        json.dump({"mode": args.mode, "metrics": {"faith": avg_faith, "prec": avg_prec, "rel": avg_rel}, "results": results}, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()