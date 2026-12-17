"""Неделя 8: экстрактивный QA на предобученном трансформере (BERT-подобная модель).

Идея та же, что у моделей недель 4–6 — найти в тексте начало и конец ответа, — но вместо
нейросети «с нуля» берётся модель, которая уже прочитала миллионы русских текстов
(например, cointegrated/rubert-tiny2 или DeepPavlov/rubert-base-cased), и дообучается
на нашей задаче. Поверх BERT стоит один линейный слой: 2 числа на каждый токен (начало, конец).

Вход модели:  [CLS] вопрос [SEP] текст [SEP]
Длинные тексты режутся на окна (max_length токенов, перекрытие stride), ответ ищется во всех окнах.

Неделя 10: «нет ответа» как в SQuAD 2.0 — если ответа нет (или он не попал в окно), модель учится
указывать на токен [CLS]. При ответе сравниваются вероятность лучшего отрезка и вероятность [CLS]:
has_answer_score = p(отрезок) / (p(отрезок) + p([CLS])). Порог для этой величины подбирается на dev.

Неделя 13: int8=True — динамическая квантизация (веса линейных слоёв хранятся в 8 битах вместо 32):
модель в ~2–4 раза меньше в памяти и быстрее на CPU, точность почти не меняется.
"""
import json
import os

import numpy as np
import torch

from .predictor import sentence_of

META_FILE = "qa_meta.json"


# ---------------------------------------------------------------- подготовка обучающих примеров
def prepare_features(tokenizer, questions, contexts, answer_starts=None, answer_texts=None,
                     max_length=384, stride=128):
    """Токенизирует пары (вопрос, текст) в окна и размечает позиции начала/конца ответа в токенах.
    Если ответ не попал в окно, обе позиции = 0 (токен [CLS]) — «в этом окне ответа нет»."""
    enc = tokenizer(questions, contexts, truncation="only_second", max_length=max_length,
                    stride=stride, return_overflowing_tokens=True, return_offsets_mapping=True,
                    padding="max_length")
    sample_map = enc.pop("overflow_to_sample_mapping")
    offsets = enc["offset_mapping"]
    if answer_starts is not None:
        starts, ends = [], []
        for i, offs in enumerate(offsets):
            s_idx = sample_map[i]
            if not answer_texts[s_idx]:                  # вопрос без ответа (неделя 10)
                starts.append(0); ends.append(0)
                continue
            a0 = answer_starts[s_idx]
            a1 = a0 + len(answer_texts[s_idx])
            seq = enc.sequence_ids(i)
            c0 = seq.index(1)
            c1 = len(seq) - 1 - seq[::-1].index(1)
            if offs[c0][0] > a0 or offs[c1][1] < a1:
                starts.append(0); ends.append(0)
                continue
            ts = c0
            while ts <= c1 and offs[ts][0] <= a0:
                ts += 1
            te = c1
            while te >= c0 and offs[te][1] >= a1:
                te -= 1
            starts.append(ts - 1); ends.append(te + 1)
        enc["start_positions"] = starts
        enc["end_positions"] = ends
    enc["sample_map"] = sample_map
    return enc


# ---------------------------------------------------------------- инференс
def quantize_int8(model):
    """Неделя 13: динамическая int8-квантизация линейных слоёв (только CPU)."""
    return torch.quantization.quantize_dynamic(model.cpu(), {torch.nn.Linear}, dtype=torch.qint8)


class TransformerPredictor:
    def __init__(self, path, device=None, max_length=384, stride=128, max_answer_tokens=30,
                 int8=False):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        self.device = "cpu" if int8 else (device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForQuestionAnswering.from_pretrained(path).eval()
        self.model = quantize_int8(model) if int8 else model.to(self.device)
        meta = {}
        if os.path.exists(os.path.join(path, META_FILE)):
            with open(os.path.join(path, META_FILE), encoding="utf-8") as f:
                meta = json.load(f)
        self.meta = meta
        self.path = path
        self.name = meta.get("name", f"Трансформер ({os.path.basename(path.rstrip('/'))})") + \
            (" [int8]" if int8 else "")
        self.max_length, self.stride = meta.get("max_length", max_length), meta.get("stride", stride)
        self.max_answer_tokens = max_answer_tokens
        self.trained_no_answer = bool(meta.get("no_answer"))

    @torch.no_grad()
    def answer_many(self, pairs, batch_size=16):
        questions = [q for _, q in pairs]
        contexts = [c for c, _ in pairs]
        enc = prepare_features(self.tok, questions, contexts, max_length=self.max_length,
                               stride=self.stride)
        n_feat = len(enc["input_ids"])
        keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
        best = [None] * len(pairs)
        null = [1.0] * len(pairs)
        for i in range(0, n_feat, batch_size):
            batch = {k: torch.tensor(enc[k][i:i + batch_size], device=self.device) for k in keys}
            out = self.model(**batch)
            S = out.start_logits.float().cpu().numpy()
            E = out.end_logits.float().cpu().numpy()
            for j in range(S.shape[0]):
                fi = i + j
                seq = enc.sequence_ids(fi)
                ctx_mask = np.array([s == 1 for s in seq])
                ctx_mask[0] = True                       # [CLS] — вариант «нет ответа»
                s_log = np.where(ctx_mask, S[j], -1e9)
                e_log = np.where(ctx_mask, E[j], -1e9)
                ps = np.exp(s_log - s_log.max()); ps /= ps.sum()
                pe = np.exp(e_log - e_log.max()); pe /= pe.sum()
                si = enc["sample_map"][fi]
                null[si] = min(null[si], float(ps[0] * pe[0]))
                ps[0] = pe[0] = 0.0
                score = np.triu(np.outer(ps, pe)) - np.triu(np.outer(ps, pe), k=self.max_answer_tokens)
                a, b = np.unravel_index(score.argmax(), score.shape)
                p = float(score[a, b])
                if best[si] is None or p > best[si][2]:
                    offs = enc["offset_mapping"][fi]
                    best[si] = (offs[a][0], offs[b][1], p)
        res = []
        for (c, _), (a0, a1, p), pn in zip(pairs, best, null):
            # подтягиваем границы до целых слов (подслова BERT иногда режут слово посередине)
            while a0 > 0 and c[a0 - 1].isalnum() and c[a0].isalnum():
                a0 -= 1
            while a1 < len(c) and c[a1 - 1].isalnum() and c[a1].isalnum():
                a1 += 1
            res.append({"answer": c[a0:a1].strip(), "confidence": p, "null_prob": pn,
                        "has_answer_score": p / (p + pn + 1e-12),
                        "sentence": sentence_of(c, a0), "char_span": (a0, a1)})
        return res

    def answer(self, context, question):
        if not context.strip() or not question.strip():
            return {"answer": "", "confidence": 0.0, "has_answer_score": 0.0, "sentence": "",
                    "char_span": (0, 0)}
        return self.answer_many([(context, question)])[0]
