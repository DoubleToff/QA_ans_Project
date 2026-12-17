"""Токенизация, нормализация и признаки совпадения.

Неделя 3: токенизатор, грубый стеммер, признаки точного совпадения.
Неделя 5: лемматизация (pymorphy3) — «рекой» и «река» теперь одно слово.
"""
import re
from collections import Counter
from functools import lru_cache

TOKEN_RE = re.compile(r"\w+(?:-\w+)*|[^\w\s]", re.UNICODE)
SENT_RE = re.compile(r"(?<=[.!?])\s+")

# Служебные слова, которые не должны давать "совпадение" вопроса и текста.
STOPWORDS = {
    "что", "кто", "где", "когда", "как", "какой", "какая", "какие", "каким", "каких",
    "какую", "какое", "какого", "каков", "какова", "сколько", "скольких", "почему",
    "чем", "чего", "чём", "чей", "чьё", "чье", "кем", "кого", "зачем",
    "в", "во", "на", "из", "с", "со", "у", "о", "об", "по", "к", "ко", "до", "за",
    "для", "от", "и", "а", "но", "ли", "же", "это", "был", "была", "было", "были",
    "его", "её", "ее", "он", "она", "оно", "они", "ещё", "еще", "также", "так",
    "является", "являются", "ли", "не", "при", "раньше", "году", "года",
}


def norm(tok: str) -> str:
    return tok.lower().replace("ё", "е")


def stem(tok: str, n: int = 5) -> str:
    """Грубый «стеммер»: первые n символов. Для русского работает как дешёвая замена лемматизации."""
    return norm(tok)[:n]


_MORPH = None


@lru_cache(maxsize=200_000)
def lemma(tok: str) -> str:
    """Начальная форма слова (неделя 5). Если pymorphy3 не установлен — откат к стеммеру."""
    global _MORPH
    t = norm(tok)
    if not any(ch.isalpha() for ch in t):
        return t
    if _MORPH is None:
        try:
            import pymorphy3
            _MORPH = pymorphy3.MorphAnalyzer()
        except ImportError:
            _MORPH = False
    if _MORPH is False:
        return stem(t)
    return _MORPH.parse(t)[0].normal_form.replace("ё", "е")


def is_punct(tok: str) -> bool:
    return not any(ch.isalnum() for ch in tok)


def tokenize(text: str):
    """Возвращает список (токен, начало, конец) — смещения нужны, чтобы вернуть ответ как подстроку текста."""
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def split_sentences(text: str):
    """Возвращает список (предложение, начало, конец)."""
    out, pos = [], 0
    for part in SENT_RE.split(text):
        start = text.find(part, pos)
        out.append((part, start, start + len(part)))
        pos = start + len(part)
    return out


def content_words(tokens):
    return [t for t in tokens if not is_punct(t) and norm(t) not in STOPWORDS]


N_FEATS_W4 = 3   # признаки недели 4
N_FEATS = 4      # + совпадение по лемме (неделя 5)


def match_features(ctx_tokens, q_tokens):
    """DrQA-подобные признаки для каждого токена контекста:
    [точное совпадение с вопросом, совпадение по основе, нормированная частота, совпадение по лемме].
    Первые три — признаки недели 4, четвёртый добавлен на неделе 5."""
    q_content = content_words(q_tokens)
    q_exact = {norm(t) for t in q_content}
    q_stem = {stem(t) for t in q_content}
    q_lemma = {lemma(t) for t in q_content}
    counts = Counter(norm(t) for t in ctx_tokens)
    n = max(len(ctx_tokens), 1)
    feats = []
    for t in ctx_tokens:
        nt = norm(t)
        feats.append([
            1.0 if nt in q_exact else 0.0,
            1.0 if stem(t) in q_stem else 0.0,
            counts[nt] / n,
            1.0 if lemma(t) in q_lemma else 0.0,
        ])
    return feats
