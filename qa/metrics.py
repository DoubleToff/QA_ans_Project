"""Метрики SQuAD: Exact Match и токенный F1 (неделя 3)."""
import re
from collections import Counter

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_answer(s: str) -> str:
    s = s.lower().replace("ё", "е")
    s = _PUNCT.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def evaluate(preds, golds):
    n = max(len(golds), 1)
    return {
        "EM": 100.0 * sum(exact_match(p, g) for p, g in zip(preds, golds)) / n,
        "F1": 100.0 * sum(f1_score(p, g) for p, g in zip(preds, golds)) / n,
        "n": len(golds),
    }
