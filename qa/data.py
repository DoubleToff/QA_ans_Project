"""Загрузка датасета, выравнивание ответа по токенам, словарь (недели 2–3).

Неделя 10: в датасете v3 есть вопросы без ответа ("is_impossible": true, "answer": "").
load_examples их пропускает (модели недель 4–6 учатся только на вопросах с ответом),
а load_impossible возвращает их отдельно — для оценки и калибровки порога.
"""
import json
from collections import Counter
from dataclasses import dataclass

from .text_utils import tokenize, norm, match_features, N_FEATS

PAD, UNK = "<pad>", "<unk>"


@dataclass
class Example:
    qid: str
    context: str
    question: str
    answer: str
    ctx_tokens: list      # [(tok, start, end)]
    q_tokens: list
    start_tok: int        # индекс первого токена ответа
    end_tok: int          # индекс последнего токена ответа (включительно)


def find_answer(context: str, answer: str, hint: str | None = None) -> int:
    base = 0
    if hint:
        base = context.find(hint)
        if base < 0:
            raise ValueError(f"hint не найден: {hint!r}")
    idx = context.find(answer, base)
    if idx < 0:
        raise ValueError(f"ответ не найден в тексте: {answer!r}")
    return idx


def char_to_token_span(ctx_tokens, a_start, a_end):
    toks = [i for i, (_, s, e) in enumerate(ctx_tokens) if s < a_end and e > a_start]
    if not toks:
        raise ValueError("не удалось выровнять ответ по токенам")
    return toks[0], toks[-1]


def load_examples(path: str, split: str):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    examples = []
    for doc in data["documents"]:
        if split != "all" and doc["split"] != split:
            continue
        ctx = doc["context"]
        ctx_tokens = tokenize(ctx)
        for i, qa in enumerate(doc["qas"]):
            if qa.get("is_impossible"):
                continue
            a_start = find_answer(ctx, qa["answer"], qa.get("hint"))
            a_end = a_start + len(qa["answer"])
            s, e = char_to_token_span(ctx_tokens, a_start, a_end)
            if ctx_tokens[s][1] != a_start or ctx_tokens[e][2] != a_end:
                raise ValueError(f"{doc['id']}: ответ {qa['answer']!r} не совпадает с границами слов — "
                                 f"добавьте поле 'hint'")
            examples.append(Example(
                qid=f"{doc['id']}_{i}", context=ctx, question=qa["question"],
                answer=qa["answer"], ctx_tokens=ctx_tokens,
                q_tokens=tokenize(qa["question"]), start_tok=s, end_tok=e,
            ))
    return examples


@dataclass
class QAItem:
    """Вопрос для оценки: answer == "" означает «в тексте нет ответа»."""
    qid: str
    doc_id: str
    context: str
    question: str
    answer: str


def load_items(path: str, split: str, kind: str = "all"):
    """kind: "answerable" | "impossible" | "all"."""
    out = []
    for doc in load_documents(path, split):
        for i, qa in enumerate(doc["qas"]):
            imp = bool(qa.get("is_impossible"))
            if (kind == "answerable" and imp) or (kind == "impossible" and not imp):
                continue
            out.append(QAItem(f"{doc['id']}_{i}", doc["id"], doc["context"], qa["question"],
                              "" if imp else qa["answer"]))
    return out


def load_hard(dataset_path: str, hard_path: str):
    """Неделя 9: перефразированные test-вопросы (те же тексты и ответы)."""
    with open(hard_path, encoding="utf-8") as f:
        hard = json.load(f)["questions"]
    docs = {d["id"]: d for d in load_documents(dataset_path, "all")}
    out = []
    for doc_id, qs in hard.items():
        d = docs[doc_id]
        answerable = [qa for qa in d["qas"] if not qa.get("is_impossible")]
        assert len(qs) == len(answerable), f"{doc_id}: {len(qs)} перефраз vs {len(answerable)} вопросов"
        for i, (q, qa) in enumerate(zip(qs, answerable)):
            out.append(QAItem(f"{doc_id}_h{i}", doc_id, d["context"], q, qa["answer"]))
    return out


def load_documents(path: str, split: str = "all"):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [d for d in data["documents"] if split == "all" or d["split"] == split]


class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, examples, min_freq: int = 1):
        cnt = Counter()
        seen_ctx = set()
        for ex in examples:
            if ex.context not in seen_ctx:
                cnt.update(norm(t) for t, _, _ in ex.ctx_tokens)
                seen_ctx.add(ex.context)
            cnt.update(norm(t) for t, _, _ in ex.q_tokens)
        words = sorted(w for w, c in cnt.items() if c >= min_freq)
        return cls([PAD, UNK] + words)

    def encode(self, tokens):
        unk = self.stoi[UNK]
        return [self.stoi.get(norm(t), unk) for t in tokens]

    def __len__(self):
        return len(self.itos)


class Featurizer:
    """Превращает пары (текст, вопрос) в тензоры для нейросетей недель 4–6.

    Что подаётся на вход модели, зависит от настроек:
      * ids         — номера слов в словаре обучающей выборки (неделя 4);
      * navec       — предобученные векторы Navec, 300 чисел на слово (неделя 5);
      * chars       — номера символов каждого слова для char-CNN (неделя 5);
      * feats       — признаки совпадения с вопросом (3 на неделе 4, 4 с леммой на неделе 5).
    """

    def __init__(self, vocab, char_vocab=None, use_navec=False, n_feats=N_FEATS):
        self.vocab, self.char_vocab = vocab, char_vocab
        self.use_navec, self.n_feats = use_navec, n_feats

    def state(self):
        return {"vocab": self.vocab.itos,
                "char_vocab": self.char_vocab.itos if self.char_vocab else None,
                "use_navec": self.use_navec, "n_feats": self.n_feats}

    @classmethod
    def from_state(cls, st):
        from .embeddings import CharVocab
        cv = CharVocab(st["char_vocab"]) if st.get("char_vocab") else None
        return cls(Vocab(st["vocab"]), cv, st.get("use_navec", False), st.get("n_feats", N_FEATS))

    def encode(self, ctx_tokens, q_tokens):
        c_words = [t for t, _, _ in ctx_tokens]
        q_words = [t for t, _, _ in q_tokens]
        x = {"c_ids": self.vocab.encode(c_words), "q_ids": self.vocab.encode(q_words),
             "c_feats": [f[: self.n_feats] for f in match_features(c_words, q_words)],
             "c_words": c_words, "q_words": q_words}
        return x

    def batch(self, items, word_dropout=0.0, device="cpu"):
        import random
        import numpy as np
        import torch

        B = len(items)
        Lc = max(len(x["c_ids"]) for x in items)
        Lq = max(len(x["q_ids"]) for x in items)
        out = {"c_ids": torch.zeros(B, Lc, dtype=torch.long),
               "q_ids": torch.zeros(B, Lq, dtype=torch.long),
               "c_feats": torch.zeros(B, Lc, self.n_feats)}
        if self.use_navec:
            from .embeddings import NAVEC_DIM, word_vectors
            out["c_vec"] = torch.zeros(B, Lc, NAVEC_DIM)
            out["q_vec"] = torch.zeros(B, Lq, NAVEC_DIM)
        if self.char_vocab is not None:
            W = self.char_vocab.MAX_WORD_LEN
            out["c_chars"] = torch.zeros(B, Lc, W, dtype=torch.long)
            out["q_chars"] = torch.zeros(B, Lq, W, dtype=torch.long)

        for i, x in enumerate(items):
            c_ids, q_ids = list(x["c_ids"]), list(x["q_ids"])
            drop_c = [word_dropout > 0 and random.random() < word_dropout for _ in c_ids]
            drop_q = [word_dropout > 0 and random.random() < word_dropout for _ in q_ids]
            # word dropout: «прячем» слово, чтобы модель училась опираться на контекст и признаки
            c_ids = [UNK_ID if d else v for v, d in zip(c_ids, drop_c)]
            q_ids = [UNK_ID if d else v for v, d in zip(q_ids, drop_q)]
            out["c_ids"][i, :len(c_ids)] = torch.tensor(c_ids)
            out["q_ids"][i, :len(q_ids)] = torch.tensor(q_ids)
            out["c_feats"][i, :len(c_ids)] = torch.tensor(x["c_feats"])
            if self.use_navec:
                cv, _ = word_vectors(x["c_words"])
                qv, _ = word_vectors(x["q_words"])
                cv[np.array(drop_c, dtype=bool)] = 0.0
                qv[np.array(drop_q, dtype=bool)] = 0.0
                out["c_vec"][i, :len(c_ids)] = torch.from_numpy(cv)
                out["q_vec"][i, :len(q_ids)] = torch.from_numpy(qv)
            if self.char_vocab is not None:
                for key, words in (("c_chars", x["c_words"]), ("q_chars", x["q_words"])):
                    for j, w in enumerate(words):
                        ids = self.char_vocab.encode_word(w)
                        out[key][i, j, :len(ids)] = torch.tensor(ids)
        return {k: v.to(device) for k, v in out.items()}


UNK_ID = 1
