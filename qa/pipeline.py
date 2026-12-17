"""Полный конвейер агента (недели 9–12): текст или база документов → поиск → чтение → ответ или «нет ответа».

    короткий текст ─────────────────────────────► ридер ─┐
    длинный текст → фрагменты → поиск top-k ────► ридер ─┼─► лучший кандидат → порог «нет ответа» → ответ
    база документов → индекс → поиск top-k ─────► ридер ─┘

Ридер — любая модель проекта (BiDAF, BERT, T5): у всех один метод answer_many.
"""
import json
import os

from .documents import split_passages
from .retrieval import PassageIndex

THRESHOLDS_FILE = "thresholds.json"
# Как выбрать ответ среди нескольких найденных фрагментов: уверенность ридера × (оценка поиска / лучшая)^RETRIEVAL_POWER.
# Без учёта поиска (степень 0) ридер часто «уверенно» отвечает из чужого фрагмента. Степень 4
# выбрана на dev-выборке (сравнивались 0, 1, 2, 4 и «только лучший фрагмент»), см. README.
RETRIEVAL_POWER = 4


def load_threshold(model_path):
    """Порог «нет ответа», подобранный на dev (calibrate.py / final_eval.py)."""
    if not model_path:
        return None
    f = os.path.join(os.path.dirname(os.path.abspath(model_path.rstrip("/\\"))), THRESHOLDS_FILE)
    if os.path.exists(f):
        with open(f, encoding="utf-8") as fh:
            return json.load(fh).get(os.path.basename(model_path.rstrip("/\\")))
    return None


def save_threshold(model_path, value):
    f = os.path.join(os.path.dirname(os.path.abspath(model_path.rstrip("/\\"))), THRESHOLDS_FILE)
    data = {}
    if os.path.exists(f):
        with open(f, encoding="utf-8") as fh:
            data = json.load(fh)
    data[os.path.basename(model_path.rstrip("/\\"))] = value
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)


class QAPipeline:
    def __init__(self, reader, threshold=None, top_k=3, max_words=120, long_words=250):
        self.reader = reader
        self.generative = getattr(reader, "generative", False)
        # у генеративной модели «нет ответа» решает сама модель, порог не нужен
        self.threshold = None if self.generative else threshold
        self.top_k, self.max_words, self.long_words = top_k, max_words, long_words

    # ---------------------------------------------------------------- общий шаг: прочитать кандидатов
    def _read(self, question, passages):
        outs = self.reader.answer_many([(p.text, question) for p, _ in passages])
        cands = []
        for (p, rscore), o in zip(passages, outs):
            a0, a1 = o["char_span"]
            cands.append(dict(o, doc=p.doc, passage=p.text, retrieval_score=rscore,
                              char_span=(p.start + a0, p.start + a1) if o["answer"] else (0, 0)))
        rmax = max((c["retrieval_score"] or 0) for c in cands) or 1.0
        for c in cands:
            rn = (c["retrieval_score"] / rmax) if c["retrieval_score"] is not None else 1.0
            c["score"] = c["has_answer_score"] * max(rn, 0.0) ** RETRIEVAL_POWER
        answered = [c for c in cands if c["answer"]]
        best = max(answered or cands, key=lambda c: c["score"])
        return self._decide(best, cands)

    def _decide(self, best, cands):
        res = dict(best, candidates=cands, has_answer=bool(best["answer"]))
        if self.threshold is not None and best["has_answer_score"] < self.threshold:
            res.update(has_answer=False, rejected_answer=best["answer"], answer="")
        return res

    # ---------------------------------------------------------------- режимы
    def ask(self, context, question, retrieval=True):
        """Вопрос по одному тексту любой длины."""
        if len(context.split()) <= self.long_words:
            o = self.reader.answer(context, question)
            return self._decide(dict(o, doc="", passage=context, retrieval_score=None), [o])
        passages = split_passages(context, max_words=self.max_words)
        if retrieval:
            idx = PassageIndex(passages)
            hits = idx.search(question, k=self.top_k)
        else:                                           # читать все фрагменты подряд
            hits = [(p, None) for p in passages]
        return self._read(question, hits)

    def ask_collection(self, index: PassageIndex, question, method="hybrid"):
        """Вопрос по базе документов (неделя 12)."""
        hits = index.search(question, k=self.top_k, method=method)
        if not hits:
            return {"answer": "", "has_answer": False, "confidence": 0.0, "doc": "",
                    "sentence": "", "candidates": []}
        return self._read(question, hits)
