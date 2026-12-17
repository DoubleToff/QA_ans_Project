"""Неделя 12: поиск нужных фрагментов в базе документов (Retrieval для RAG).

Два способа искать и их комбинация:
* BM25 (лексический поиск) — «как поисковик»: важны совпадающие слова вопроса и фрагмента,
  редкие слова весят больше частых. Слова сравниваются по леммам («рекой» = «река»).
* Плотный поиск (dense) — вопрос и фрагмент превращаются в векторы смысла (среднее векторов
  слов Navec), и сравнивается угол между векторами. Находит фрагменты и без общих слов,
  если смысл близок («столица» ~ «главный город»).
* Гибрид — взвешенная сумма обеих оценок (по умолчанию 0.7·BM25 + 0.3·dense).

Найденные фрагменты затем читает модель-ридер (qa/pipeline.py) — это и есть схема
Retrieval-Augmented: «найди → прочитай → ответь».
"""
import math
import pickle
from collections import Counter

import numpy as np

from .documents import Passage, split_passages
from .text_utils import tokenize, lemma, is_punct, norm, STOPWORDS


def index_terms(text):
    return [lemma(t) for t, _, _ in tokenize(text)
            if not is_punct(t) and norm(t) not in STOPWORDS]


class PassageIndex:
    def __init__(self, passages, k1=1.5, b=0.75, use_dense=True):
        self.passages = list(passages)
        self.k1, self.b = k1, b
        self.terms = [Counter(index_terms(p.text)) for p in self.passages]
        self.lens = np.array([sum(t.values()) for t in self.terms], dtype=np.float32)
        self.avg_len = float(self.lens.mean()) if len(self.lens) else 1.0
        df = Counter()
        for t in self.terms:
            df.update(t.keys())
        n = len(self.passages)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.dense = None
        if use_dense:
            try:
                self.dense = np.stack([self._embed(p.text) for p in self.passages]) \
                    if self.passages else None
            except ImportError:                     # нет natasha/navec — работает только BM25
                self.dense = None

    # ------------------------------------------------------------ построение
    @classmethod
    def from_texts(cls, named_texts, max_words=120, **kw):
        """named_texts: [(название документа, текст)]."""
        ps = []
        for name, text in named_texts:
            ps += split_passages(text, doc=name, max_words=max_words)
        return cls(ps, **kw)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------ оценки
    @staticmethod
    def _embed(text):
        from .embeddings import word_vector
        vecs = [word_vector(t) for t, _, _ in tokenize(text)
                if not is_punct(t) and norm(t) not in STOPWORDS]
        vecs = [v for v in vecs if v is not None]
        if not vecs:
            return np.zeros(300, dtype=np.float32)
        v = np.mean(vecs, axis=0)
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)

    def bm25_scores(self, query):
        q = index_terms(query)
        scores = np.zeros(len(self.passages), dtype=np.float32)
        for i, tf in enumerate(self.terms):
            denom_base = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg_len)
            s = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + denom_base)
            scores[i] = s
        return scores

    def dense_scores(self, query):
        if self.dense is None:
            return np.zeros(len(self.passages), dtype=np.float32)
        return self.dense @ self._embed(query)

    def search(self, query, k=5, method="hybrid", alpha=0.7):
        """Возвращает [(Passage, оценка)] — k лучших фрагментов."""
        if not self.passages:
            return []
        if method == "bm25" or self.dense is None:
            sc = self.bm25_scores(query)
        elif method == "dense":
            sc = self.dense_scores(query)
        else:
            bm = self.bm25_scores(query)
            bm = bm / bm.max() if bm.max() > 0 else bm
            sc = alpha * bm + (1 - alpha) * np.clip(self.dense_scores(query), 0, None)
        top = np.argsort(-sc)[:k]
        return [(self.passages[i], float(sc[i])) for i in top]
