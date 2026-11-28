"""Общие настройки LLM для app.py, generate_answer.py и evaluate.py.
Сменить модель: $env:RAG_MODEL="qwen2.5:7b" (PowerShell) или поправить значение ниже.
"""
import os

MODEL = os.getenv("RAG_MODEL", "qwen2.5:7b")
OLLAMA_URL = "http://localhost:11434/api/generate"
NUM_CTX = 4096          # без этого Ollama может молча обрезать длинный промпт
ANSWER_TEMP = 0.1       # температура ответа: одинакова в CLI, веб-интерфейсе и оценке
REWRITE_TEMP = 0.0      # переписывание запроса должно быть детерминированным