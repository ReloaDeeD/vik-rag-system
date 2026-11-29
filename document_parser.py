"""Парсер документов (txt/md, pdf, docx) -> список блоков ParsedBlock.

PDF: текст берётся по абзацным блокам, а не по целой странице; блоки склеиваются в
пункты (1.1., 2.4.1. ...); английские блоки двуязычных документов отбрасываются;
повторяющиеся колонтитулы и номера страниц убираются.
"""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import docx
import pymupdf as fitz


@dataclass
class ParsedBlock:
    text: str
    locator: str  # "стр. 3, п. 2.1", "text block 5" и т.д.


# Начало пункта: "1.", "1.1.", "2.4.1.", "2.2.10.Текст" или "5.1 Текст" (но не "15 марта", не "10.12.2025")
CLAUSE_RE = re.compile(
    r"^(\d{1,2}(?:\.\d{1,2})*\.(?=\s|[А-Яа-яЁёA-Za-z])|\d{1,2}(?:\.\d{1,2})+(?=\s))"
)
TERMINAL = (".", ";", "!", "?")

# PyMuPDF часто склеивает несколько пунктов в один блок: режем по номерам внутри блока.
# Номер должен идти после конца предложения (слово из 3+ букв и знак), чтобы не резать "п. 1.2. Условий".
_CLAUSE_START = r"\d{1,2}(?:\.\d{1,2})*\.(?=\s|[А-Яа-яЁёA-Za-z])|\d{1,2}(?:\.\d{1,2})+(?=\s)"
SPLIT_RE = re.compile(rf"(?<=\w{{3}}[.;:!?])\s+(?={_CLAUSE_START})")


def _clean(text: str) -> str:
    """Склеивает строки блока в один абзац, убирает переносы слов."""
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\n(?=[а-яёa-z])", "", text)
    text = re.sub(r"[┌┐└┘─│═║╔╗╚╝]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _is_foreign(text: str) -> bool:
    """Длинный блок почти без кириллицы (английская колонка двуязычного документа)."""
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 25:
        return False
    cyr = sum(1 for c in letters if "а" <= c.lower() <= "я" or c.lower() == "ё")
    return cyr / len(letters) < 0.2


def _parse_pdf(path: Path) -> list[ParsedBlock]:
    doc = fitz.open(path)
    pages: list[list[str]] = []
    for page in doc:
        items = []
        for b in page.get_text("blocks"):
            if b[6] != 0:  # не текстовый блок (картинка)
                continue
            t = _clean(b[4])
            if not t or re.fullmatch(r"\d{1,3}", t) or _is_foreign(t):
                continue
            if re.search(r"\.{5,}", t):  # строка оглавления: "1. ОБЩИЕ ПОЛОЖЕНИЯ ..... 3"
                continue
            items.extend(SPLIT_RE.split(t))
        pages.append(items)
    if not any(pages):
        raise ValueError("PDF не содержит текстового слоя (возможно, это скан).")

    # Колонтитулы: блок на многих страницах оставляем только на первой из них
    counts = Counter(t for items in pages for t in set(items))
    n = len(pages)
    repeated = {t for t, c in counts.items() if c >= 3 and c >= 0.3 * n and len(t) < 150}
    seen: set[str] = set()
    for items in pages:
        kept = []
        for t in items:
            if t in repeated:
                if t in seen:
                    continue
                seen.add(t)
            kept.append(t)
        items[:] = kept

    # Склейка блоков в пункты
    units: list[list[str]] = []  # [текст, locator]
    cur = None
    for page_no, items in enumerate(pages, 1):
        for idx, t in enumerate(items):
            m = CLAUSE_RE.match(t)
            if m:
                cur = [t, f"стр. {page_no}, п. {m.group(1).rstrip('.')}"]
                units.append(cur)
                continue
            if cur is not None:
                if idx > 0:
                    cur[0] += " " + t          # продолжение пункта на той же странице
                    continue
                # первый блок новой страницы: продолжение, если пункт оборван на полуслове
                broken = not (cur[0].endswith(TERMINAL) or cur[0][-1].isdigit())
                if t[0].islower() or broken:
                    cur[0] += " " + t
                    continue
            cur = None
            units.append([t, f"стр. {page_no}"])
    return [ParsedBlock(text=u[0], locator=u[1]) for u in units]


def parse_document(path: Path) -> list[ParsedBlock]:
    """Извлекает текст из файла и разбивает его на логические блоки."""
    ext = path.suffix.lower()
    blocks: list[ParsedBlock] = []

    if ext in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for i, p in enumerate(paragraphs):
            blocks.append(ParsedBlock(text=p, locator=f"text block {i+1}"))

    elif ext == ".pdf":
        try:
            blocks = _parse_pdf(path)
        except Exception as e:
            raise RuntimeError(f"Ошибка чтения PDF {path.name}: {e}")

    elif ext == ".docx":
        try:
            d = docx.Document(path)
            for i, para in enumerate(d.paragraphs):
                text = para.text.strip()
                if text:
                    blocks.append(ParsedBlock(text=text, locator=f"paragraph {i+1}"))
            for t_idx, table in enumerate(d.tables):
                for r_idx, row in enumerate(table.rows):
                    row_text = " | ".join(cell.text.strip() for cell in row.cells)
                    if row_text.strip():
                        blocks.append(ParsedBlock(
                            text=f"[Table {t_idx+1}] {row_text}",
                            locator=f"table {t_idx+1}, row {r_idx+1}",
                        ))
        except Exception as e:
            raise RuntimeError(f"Ошибка чтения DOCX {path.name}: {e}")
    else:
        raise ValueError(f"Неподдерживаемый формат: {ext}")

    return blocks