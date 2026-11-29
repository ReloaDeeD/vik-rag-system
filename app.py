"""Веб-интерфейс ассистента по корпоративным документам VK (Streamlit).
Запуск: streamlit run app.py
"""
import json
import re
import sqlite3
import urllib.request
from pathlib import Path

import streamlit as st

import search_engine
from config import ANSWER_TEMP, MODEL, NUM_CTX, OLLAMA_URL, REWRITE_TEMP
from indexer import connect, index_document
from prompts import NO_ANSWER, RAG_PROMPT, REWRITE_PROMPT, build_context
from search_engine import hybrid_search

st.set_page_config(page_title="Ассистент по документам VK", page_icon="💬", layout="centered")

# --- Константы ---
DB_PATH = "data/metadata.db"
UPLOAD_DIR = Path("docs")
UPLOAD_DIR.mkdir(exist_ok=True)

# Примеры вопросов на стартовом экране (по текущим документам)
QUICK_QUERIES = [
    "Как сообщить о нарушении анонимно?",
    "Какой минимальный срок подачи заявок на конкурс?",
    "Можно ли торговать акциями компании, зная инсайдерскую информацию?",
    "По какой цене размещались дополнительные акции?",
]

# Вопросы про состав базы обрабатываются без LLM
META = ("какие документы", "список документов", "что есть в базе", "какие файлы")

# Читаемые названия документов (по началу имени файла в нижнем регистре)
DISPLAY_NAMES = {
    "politika-v-oblasti": "Политика в области устойчивого развития",
    "polozhenie_otkryityij": "Положение об открытом конкурсе на выбор аудитора",
    "кодекс_корп": "Кодекс корпоративного поведения VK",
    "отчет_об_итогах": "Отчёт об итогах дополнительного выпуска акций",
    "условия_совершения": "Условия операций инсайдеров с финансовыми инструментами",
}

CSS = """
<style>
.block-container { padding-top: 2.2rem; max-width: 860px; }
.hero h1 { margin-bottom: .1rem; }
.hero p { opacity: .75; margin-top: 0; }
.chip { display:inline-block; padding:2px 11px; border-radius:999px; font-size:.78rem;
        border:1px solid rgba(128,128,128,.35); margin:0 6px 6px 0; }
.chip.ok  { border-color: rgba(46,160,67,.55);  color: rgb(46,160,67); }
.chip.bad { border-color: rgba(218,54,51,.55); color: rgb(218,54,51); }
.src-meta { font-size:.82rem; opacity:.7; }
.badge-used { font-size:.72rem; padding:1px 9px; border-radius:999px; margin-left:8px;
              background: rgba(0,119,255,.14); color: rgb(0,119,255); }
.doc-item { font-size:.9rem; margin-bottom:.35rem; line-height:1.25; }
.doc-item span { opacity:.6; font-size:.78rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def pretty_title(filename: str) -> str:
    low = filename.lower()
    for prefix, name in DISPLAY_NAMES.items():
        if low.startswith(prefix):
            return name
    return Path(filename).stem.replace("_", " ")


def is_refusal(answer: str) -> bool:
    return "нет ответа на этот вопрос" in answer.lower()


# --- LLM ---
def _payload(prompt: str, temperature: float, stream: bool) -> bytes:
    return json.dumps({
        "model": MODEL, "prompt": prompt, "stream": stream,
        "options": {"temperature": temperature, "num_ctx": NUM_CTX},
    }).encode("utf-8")


def ask_llm(prompt: str, temperature: float = ANSWER_TEMP) -> str:
    req = urllib.request.Request(OLLAMA_URL, data=_payload(prompt, temperature, False),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))["response"]


def stream_llm(prompt: str, temperature: float = ANSWER_TEMP):
    """Генератор кусков ответа: текст появляется по мере генерации."""
    req = urllib.request.Request(OLLAMA_URL, data=_payload(prompt, temperature, True),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        for line in resp:
            if not line.strip():
                continue
            data = json.loads(line.decode("utf-8"))
            if data.get("response"):
                yield data["response"]
            if data.get("done"):
                break


@st.cache_data(ttl=15, show_spinner=False)
def ollama_status() -> tuple[bool, bool]:
    """(сервер Ollama отвечает, нужная модель установлена)."""
    try:
        url = OLLAMA_URL.rsplit("/api/", 1)[0] + "/api/tags"
        with urllib.request.urlopen(url, timeout=2) as r:
            names = [m.get("name", "") for m in json.loads(r.read().decode("utf-8")).get("models", [])]
    except Exception:
        return False, False
    return True, MODEL in names or f"{MODEL}:latest" in names


# --- БД ---
def ensure_schema():
    """Журнал запросов мог быть создан без колонки feedback (например, после пересборки БД)."""
    try:
        sql = sqlite3.connect(DB_PATH)
        cols = [r[1] for r in sql.execute("PRAGMA table_info(query_log)").fetchall()]
        if cols and "feedback" not in cols:
            sql.execute("ALTER TABLE query_log ADD COLUMN feedback INTEGER DEFAULT 0")
            sql.commit()
        sql.close()
    except Exception:
        pass


def log_query(question: str, answer: str, hits: list, best_dist: float | None):
    """Пишет запрос в журнал, возвращает id записи (для голосования) или None, если журнал недоступен."""
    try:
        sql = sqlite3.connect(DB_PATH)
        cur = sql.execute(
            "INSERT INTO query_log (question, answer, source_chunk_ids, best_distance) VALUES (?, ?, ?, ?)",
            (question, answer, json.dumps([h.chunk_id for h in hits], ensure_ascii=False), best_dist),
        )
        sql.commit()
        qid = cur.lastrowid
        sql.close()
        return qid
    except Exception:
        return None


def save_feedback(query_id: int, value: int):
    try:
        sql = sqlite3.connect(DB_PATH)
        sql.execute("UPDATE query_log SET feedback = ? WHERE rowid = ?", (value, query_id))
        sql.commit()
        sql.close()
    except Exception as e:
        st.toast(f"Не удалось сохранить оценку: {e}")


def get_documents() -> list[tuple[str, str, int]]:
    """[(имя файла, формат, число фрагментов)]."""
    try:
        sql = sqlite3.connect(DB_PATH)
        rows = sql.execute(
            "SELECT d.title, d.format, COUNT(c.id) FROM documents d "
            "LEFT JOIN chunks c ON c.document_id = d.id GROUP BY d.id ORDER BY d.title"
        ).fetchall()
        sql.close()
        return rows
    except Exception:
        return []


def refresh_search_index():
    """После загрузки файлов поиск должен перечитать чанки (BM25 строится один раз за процесс)."""
    search_engine._bm25 = None
    search_engine._bm25_ids = None
    search_engine._chroma_coll = None


# --- Обработка вопроса ---
def retrieve(prompt: str, history_messages: list):
    """Поиск. Возвращает (hits, поисковый запрос, готовый ответ без LLM или None).
    history_messages: вся переписка, последним идёт текущий вопрос пользователя."""
    if any(p in prompt.lower() for p in META):
        rows = get_documents()
        listing = "\n".join(f"- **{pretty_title(t)}** ({f}, фрагментов: {n})" for t, f, n in rows)
        return [], prompt, f"В базе знаний сейчас {len(rows)} документ(ов):\n\n{listing}"

    previous = history_messages[:-1]
    history_str = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in previous[-4:])
    # Без истории переписывать нечего: на коротких вопросах модель начинает выдумывать слова
    rewritten = prompt
    if history_str.strip():
        try:
            rewritten = ask_llm(REWRITE_PROMPT.format(history=history_str, question=prompt),
                                temperature=REWRITE_TEMP).strip() or prompt
        except Exception:
            pass  # LLM недоступна: ищем исходным вопросом
    return hybrid_search(rewritten), rewritten, None


def build_prompt(question: str, hits: list, history_messages: list) -> str:
    previous = history_messages[:-1]
    chat_history = "\n".join(
        [f"Пользователь: {m['content']}" for m in previous if m["role"] == "user"][-2:]
    )
    return RAG_PROMPT.format(history=chat_history, context=build_context(hits), question=question)


def answer_question(question: str):
    """Ищет, стримит ответ, пишет в журнал и добавляет ответ ассистента в историю."""
    messages = st.session_state.messages
    with st.chat_message("assistant"):
        with st.status("Ищу в документах…", expanded=False) as status:
            hits, rewritten, direct = retrieve(question, messages)
            status.update(label="Поиск завершён", state="complete")

        qid = None
        if direct is not None:
            answer = direct
            st.markdown(answer)
        elif not hits:
            answer = NO_ANSWER
            st.markdown(answer)
        else:
            try:
                answer = st.write_stream(stream_llm(build_prompt(question, hits, messages)))
                if not isinstance(answer, str):
                    answer = "".join(str(x) for x in answer)
                answer = answer.strip() or NO_ANSWER
                best = hits[0].vec_dist if hits[0].vec_dist >= 0 else None
                qid = log_query(question, answer, hits, best)
            except Exception as e:
                answer = f"Локальная LLM недоступна: {e}. Запустите Ollama и повторите вопрос."
                st.error(answer)
                hits = []

    messages.append({
        "role": "assistant", "content": answer, "hits": hits, "query_id": qid,
        "rewritten": rewritten if rewritten != question else "",
    })
    st.rerun()


# --- Отрисовка ---
def cited_numbers(answer: str) -> set[int]:
    nums: set[int] = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        nums.update(int(x) for x in re.findall(r"\d+", group))
    return nums


def render_sources(hits: list, answer: str = ""):
    """Источники карточками: документ, страница/пункт, фрагмент; отмечены те, на которые ссылается ответ."""
    if not hits or not st.session_state.get("show_sources", True):
        return
    refused = is_refusal(answer)
    cited = cited_numbers(answer)
    label = "Что нашёл поиск (в ответе не использовано)" if refused else f"Источники ({len(hits)})"
    with st.expander(label):
        for n, h in enumerate(hits, 1):
            place = h.locator or f"фрагмент {h.chunk_index}"
            badge = '<span class="badge-used">использован в ответе</span>' if (n in cited and not refused) else ""
            with st.container(border=True):
                st.markdown(
                    f"**[{n}] {pretty_title(h.title)}** <span class='src-meta'>· {place}</span>{badge}",
                    unsafe_allow_html=True,
                )
                text = h.content.replace("\n", " ")
                st.caption(text if len(text) <= 600 else text[:600].rstrip() + "…")


def render_feedback(qid):
    if qid is None:
        return
    if qid in st.session_state.voted:
        st.caption("Спасибо, оценка учтена")
        return
    col1, col2, _ = st.columns([0.08, 0.08, 0.84])
    if col1.button("👍", key=f"up_{qid}", help="Ответ помог"):
        save_feedback(qid, 1)
        st.session_state.voted.add(qid)
        st.rerun()
    if col2.button("👎", key=f"down_{qid}", help="Ответ не помог"):
        save_feedback(qid, -1)
        st.session_state.voted.add(qid)
        st.rerun()


def render_message(msg: dict):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] != "assistant":
            return
        if msg.get("rewritten"):
            st.caption(f"Поиск выполнен по уточнённому запросу: {msg['rewritten']}")
        render_sources(msg.get("hits") or [], msg["content"])
        render_feedback(msg.get("query_id"))


def chat_markdown() -> str:
    """Диалог в Markdown для скачивания."""
    lines = ["# Диалог с ассистентом по документам VK", ""]
    for m in st.session_state.messages:
        if m["role"] == "user":
            lines += [f"**Вопрос:** {m['content']}", ""]
            continue
        lines += [m["content"], ""]
        used = cited_numbers(m["content"])
        for n, h in enumerate(m.get("hits") or [], 1):
            if n in used:
                lines.append(f"- [{n}] {pretty_title(h.title)}, {h.locator}")
        lines.append("")
    return "\n".join(lines)


def queue_question(q: str):
    st.session_state.pending = q


# --- Состояние ---
ensure_schema()
for key, default in (("messages", []), ("voted", set()), ("indexed_files", set()), ("upload_msgs", [])):
    if key not in st.session_state:
        st.session_state[key] = default

server_ok, model_ok = ollama_status()
docs = get_documents()

# --- Боковая панель ---
with st.sidebar:
    st.title("Ассистент VK")
    status_chip = ('<span class="chip ok">Ollama работает</span>' if server_ok
                   else '<span class="chip bad">Ollama недоступна</span>')
    model_chip = (f'<span class="chip ok">{MODEL}</span>' if model_ok
                  else f'<span class="chip bad">{MODEL}: не найдена</span>')
    st.markdown(status_chip + model_chip, unsafe_allow_html=True)
    if server_ok and not model_ok:
        st.caption(f"Установите модель: `ollama pull {MODEL}`")

    st.subheader("База знаний")
    col1, col2 = st.columns(2)
    col1.metric("Документы", len(docs))
    col2.metric("Фрагменты", sum(n for _, _, n in docs))
    for title, fmt, n in docs:
        st.markdown(f"<div class='doc-item'>{pretty_title(title)}<br><span>{fmt} · {n} фрагм.</span></div>",
                    unsafe_allow_html=True)

    with st.expander("Загрузить документы"):
        uploaded = st.file_uploader("PDF, DOCX, TXT, MD", type=["pdf", "docx", "txt", "md"],
                                    accept_multiple_files=True)
        new_files = [f for f in (uploaded or []) if f"{f.name}:{f.size}" not in st.session_state.indexed_files]
        if new_files:
            with st.spinner("Индексация…"):
                sql, coll = connect()
                msgs = []
                for file in new_files:
                    save_path = UPLOAD_DIR / file.name
                    save_path.write_bytes(file.getbuffer())
                    try:
                        msgs.append(index_document(save_path, sql, coll))
                    except Exception as e:
                        msgs.append(f"Ошибка {file.name}: {e}")
                    st.session_state.indexed_files.add(f"{file.name}:{file.size}")
                sql.close()
                refresh_search_index()
            st.session_state.upload_msgs = msgs
            st.rerun()
        for m in st.session_state.upload_msgs:
            st.caption(m)

    st.subheader("Диалог")
    st.toggle("Показывать источники", value=True, key="show_sources")
    if st.button("Новый диалог", use_container_width=True, disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()
    if st.session_state.messages:
        st.download_button("Скачать диалог (.md)", data=chat_markdown(), file_name="dialog.md",
                           mime="text/markdown", use_container_width=True)

# --- Основная область ---
st.markdown(
    "<div class='hero'><h1>Ассистент по документам VK</h1>"
    "<p>Отвечает только по загруженным документам и показывает источник: документ, страницу и пункт.</p></div>",
    unsafe_allow_html=True,
)
if not server_ok:
    st.warning("Не удаётся подключиться к Ollama. Запустите её (`ollama serve`) и обновите страницу.")

if not st.session_state.messages:
    st.markdown("##### С чего начать")
    cols = st.columns(2)
    for i, q in enumerate(QUICK_QUERIES):
        cols[i % 2].button(q, key=f"quick_{i}", on_click=queue_question, args=(q,), use_container_width=True)
    if docs:
        st.caption("Можно спросить про: " + "; ".join(pretty_title(t) for t, _, _ in docs) + ".")

for message in st.session_state.messages:
    render_message(message)

typed = st.chat_input("Задайте вопрос по документам…")
question = st.session_state.pop("pending", None) or typed
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    answer_question(question)