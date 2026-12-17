"""Неделя 9: работа с длинными документами.

* load_document(path) — текст из .txt, .pdf или .docx;
* split_passages(text) — нарезка длинного текста на фрагменты (passages) по предложениям
  с перекрытием, чтобы ответ не потерялся на границе двух фрагментов.

Дальше фрагменты либо читаются моделью все подряд, либо сначала отбираются поиском
(qa/retrieval.py), и модель читает только самые подходящие.
"""
import os
import re
from dataclasses import dataclass

from .text_utils import split_sentences


def _clean(text: str) -> str:
    text = text.replace("­", "")                    # мягкие переносы из PDF
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # перенос слова по слогам в PDF
    text = re.sub(r"[ \t ]+", " ", text)
    # короткая строка без точки в конце (заголовок) — отдельный абзац, а не начало предложения
    text = re.sub(r"(?m)^([^\n.!?:;,]{1,60})\n(?=[A-ZА-ЯЁ«])", r"\1\n\n", text)
    text = re.sub(r"\s*\n\s*\n\s*", "\n\n", text)         # абзацы сохраняем
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)          # одиночный перенос строки — пробел
    return text.strip()


def load_document(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        raw = "\n\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    elif ext == ".docx":
        import docx
        raw = "\n\n".join(p.text for p in docx.Document(path).paragraphs)
    elif ext in (".txt", ".md", ""):
        with open(path, encoding="utf-8", errors="replace") as f:
            raw = f.read()
    else:
        raise ValueError(f"Неподдерживаемый формат: {ext} (нужен .txt, .pdf или .docx)")
    text = _clean(raw)
    if not text:
        raise ValueError(f"В файле {os.path.basename(path)} не найден текст "
                         f"(возможно, это скан — нужен PDF с текстовым слоем)")
    return text


@dataclass
class Passage:
    doc: str        # название документа
    text: str
    start: int      # смещение фрагмента в тексте документа (в символах)


def split_passages(text: str, doc: str = "", max_words: int = 120, overlap: int = 1):
    """Фрагменты примерно по max_words слов, границы — по концам предложений.
    Фрагмент не пересекает границу абзаца (чтобы не смешивать разные темы), а короткий абзац-заголовок
    приклеивается к началу следующего фрагмента. overlap — сколько последних предложений фрагмента
    повторить в начале следующего внутри длинного абзаца."""
    out, pending = [], None                     # pending — позиция начала заголовка
    for para_start, para in _paragraphs(text):
        sents = [(s, para_start + a, para_start + b) for s, a, b in split_sentences(para) if s.strip()]
        if not sents:
            continue
        if len(para.split()) < 12 and not para.rstrip().endswith((".", "!", "?")):
            pending = para_start if pending is None else pending
            continue
        i = 0
        while i < len(sents):
            j, words = i, 0
            while j < len(sents) and (words == 0 or words + len(sents[j][0].split()) <= max_words):
                words += len(sents[j][0].split())
                j += 1
            a, b = sents[i][1], sents[j - 1][2]
            if pending is not None:
                a, pending = pending, None
            out.append(Passage(doc, text[a:b], a))
            if j >= len(sents):
                break
            i = max(i + 1, j - overlap)
    if pending is not None:                     # документ заканчивается заголовком
        out.append(Passage(doc, text[pending:], pending))
    return out


def _paragraphs(text):
    pos = 0
    for part in text.split("\n\n"):
        start = text.find(part, pos)
        yield start, part
        pos = start + len(part)
