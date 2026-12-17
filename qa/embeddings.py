"""Неделя 5: предобученные эмбеддинги слов (Navec) и символьный словарь.

Navec — русские векторы слов (250 тыс. слов × 300 чисел), обученные на корпусе новостей
размером ~1 млрд слов (проект Natasha). Они уже «знают», что «город» и «столица» близки,
даже если этих слов нет в нашем маленьком датасете.

Файл с векторами входит в pip-пакет `natasha`, поэтому отдельно ничего скачивать не нужно.
"""
import os
from functools import lru_cache

import numpy as np

from .text_utils import norm

NAVEC_DIM = 300
_NAVEC = None


def _navec_path():
    env = os.environ.get("NAVEC_PATH")
    if env:
        return env
    import natasha
    return os.path.join(os.path.dirname(natasha.__file__), "data", "emb",
                        "navec_news_v1_1B_250K_300d_100q.tar")


def navec():
    global _NAVEC
    if _NAVEC is None:
        from navec import Navec
        _NAVEC = Navec.load(_navec_path())
    return _NAVEC


@lru_cache(maxsize=300_000)
def word_vector(tok: str):
    """Вектор слова или None, если слова нет в Navec (числа, редкие имена)."""
    nv = navec()
    for cand in (tok.lower(), norm(tok)):
        if cand in nv:
            return nv[cand]
    return None


def word_vectors(tokens):
    """(L, 300) матрица векторов и маска «слово найдено в Navec»."""
    out = np.zeros((len(tokens), NAVEC_DIM), dtype=np.float32)
    found = np.zeros(len(tokens), dtype=np.float32)
    for i, t in enumerate(tokens):
        v = word_vector(t)
        if v is not None:
            out[i] = v
            found[i] = 1.0
    return out, found


def oov_rate(tokens):
    tokens = [t for t in tokens if any(ch.isalpha() for ch in t)]
    if not tokens:
        return 0.0
    return sum(word_vector(t) is None for t in tokens) / len(tokens)


class CharVocab:
    """Символьный словарь для char-CNN: 0 — пустышка, 1 — неизвестный символ."""

    MAX_WORD_LEN = 16

    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, examples, min_freq=2):
        from collections import Counter
        cnt = Counter()
        for ex in examples:
            for t, _, _ in ex.ctx_tokens + ex.q_tokens:
                cnt.update(t.lower())
        return cls(["<pad>", "<unk>"] + sorted(c for c, n in cnt.items() if n >= min_freq))

    def encode_word(self, tok):
        ids = [self.stoi.get(c, 1) for c in tok.lower()[: self.MAX_WORD_LEN]]
        return ids or [1]

    def __len__(self):
        return len(self.itos)
