"""Бейзлайн недели 3: эвристика без обучения.

1. Выбираем предложение с наибольшим совпадением основ слов с вопросом.
2. Внутри него берём самый длинный непрерывный фрагмент из слов, которых нет в вопросе.
Этот бейзлайн — точка отсчёта: нейросеть недели 4 должна его обогнать.
"""
from .text_utils import tokenize, split_sentences, content_words, stem, is_punct, norm, STOPWORDS


def best_sentence(context: str, question: str):
    q_stems = {stem(t) for t in content_words([t for t, _, _ in tokenize(question)])}
    best, best_score = None, -1.0
    for sent, s, e in split_sentences(context):
        words = content_words([t for t, _, _ in tokenize(sent)])
        if not words:
            continue
        overlap = sum(1 for w in words if stem(w) in q_stems)
        score = overlap + 0.01 * overlap / len(words)
        if score > best_score:
            best, best_score = (sent, s, e), score
    return best


def answer(context: str, question: str) -> dict:
    sent, s0, _ = best_sentence(context, question)
    q_stems = {stem(t) for t, _, _ in tokenize(question)}
    toks = tokenize(sent)
    runs, cur = [], []
    for tok, s, e in toks:
        new_word = not is_punct(tok) and stem(tok) not in q_stems
        if new_word or (cur and tok in {",", "-", "«", "»"}):
            cur.append((tok, s, e))
        else:
            if cur:
                runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs = [r for r in runs if any(norm(t) not in STOPWORDS and not is_punct(t) for t, _, _ in r)]
    if not runs:
        return {"answer": sent, "sentence": sent, "score": 0.0}
    run = max(runs, key=len)
    while run and is_punct(run[-1][0]) and run[-1][0] != "»":
        run = run[:-1]
    a = sent[run[0][1]:run[-1][2]]
    return {"answer": a, "sentence": sent, "score": None}
