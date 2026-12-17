"""Инференс: загрузка любой модели проекта и ответ на вопрос по тексту.

Все предикторы имеют один и тот же метод:
    predictor.answer(context, question) -> {"answer", "confidence", "sentence", "char_span"}
поэтому агенту и скрипту оценки всё равно, какая модель внутри.
"""
import os

import torch

from .data import Featurizer
from .model import build_model
from .text_utils import tokenize, split_sentences

WINDOW, STRIDE = 300, 150


def save_checkpoint(path, model, featurizer, extra=None):
    torch.save({"config": model.config, "state_dict": model.state_dict(),
                "featurizer": featurizer.state(), "extra": extra or {}}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if "featurizer" not in ck:                       # чекпойнт недели 4
        raise ValueError("Это чекпойнт недели 4 — запускайте его из архива qa_agent_week4.")
    model = build_model(ck["config"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, Featurizer.from_state(ck["featurizer"]), ck.get("extra", {})


def sentence_of(context, char_pos):
    return next((s for s, a, b in split_sentences(context) if a <= char_pos < b), "")


class Predictor:
    """Предиктор для моделей недель 4–6 (DrQA, BiDAF)."""

    def __init__(self, model, featurizer, device="cpu", name=""):
        self.model, self.feat, self.device = model, featurizer, device
        self.name = name or model.config["arch"]

    @classmethod
    def from_checkpoint(cls, path, device="cpu", int8=False):
        model, feat, extra = load_checkpoint(path, device)
        name = extra.get("name", os.path.basename(path))
        if int8:                                      # неделя 13: int8 для LSTM и линейных слоёв
            model = torch.quantization.quantize_dynamic(model, {torch.nn.LSTM, torch.nn.Linear},
                                                        dtype=torch.qint8)
            name += " [int8]"
        p = cls(model, feat, device, name)
        p.path = path
        return p

    def _windows(self, toks):
        if len(toks) <= WINDOW:
            return [(0, toks)]
        out = []
        for s in range(0, len(toks), STRIDE):
            out.append((s, toks[s:s + WINDOW]))
            if s + WINDOW >= len(toks):
                break
        return out

    @torch.no_grad()
    def predict_tokens(self, pairs, batch_size=32):
        """pairs: [(ctx_tokens, q_tokens)] → [(start_tok, end_tok, prob)]."""
        self.model.eval()
        jobs = []                                      # (номер пары, сдвиг окна, encoded)
        for pi, (ctx, q) in enumerate(pairs):
            for off, win in self._windows(ctx):
                jobs.append((pi, off, self.feat.encode(win, q)))
        best = [None] * len(pairs)
        for i in range(0, len(jobs), batch_size):
            chunk = jobs[i:i + batch_size]
            s, e = self.model(self.feat.batch([j[2] for j in chunk], device=self.device))
            for (pi, off, _), (a, b, p) in zip(chunk, self.model.decode(s, e)):
                if best[pi] is None or p > best[pi][2]:
                    best[pi] = (a + off, b + off, p)
        return best

    def answer_many(self, pairs):
        """pairs: [(context, question)] → список ответов."""
        tok = [(tokenize(c), tokenize(q)) for c, q in pairs]
        res = self.predict_tokens(tok)
        out = []
        for (c, _), (ct, _), (s, e, p) in zip(pairs, tok, res):
            a0, a1 = ct[s][1], ct[e][2]
            out.append({"answer": c[a0:a1], "confidence": p, "has_answer_score": p,
                        "sentence": sentence_of(c, a0), "char_span": (a0, a1)})
        return out

    def answer(self, context, question):
        if not tokenize(context) or not tokenize(question):
            return {"answer": "", "confidence": 0.0, "has_answer_score": 0.0, "sentence": "",
                    "char_span": (0, 0)}
        return self.answer_many([(context, question)])[0]


def load_predictor(path, device=None, int8=False):
    """Папка трансформера: экстрактивный BERT (неделя 8) или генеративный T5 (неделя 11);
    файл .pt — модели недель 4–6. int8=True — квантованная версия (неделя 13)."""
    if os.path.isdir(path):
        import json
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg.get("is_encoder_decoder"):
            from .generative import GenerativePredictor
            return GenerativePredictor(path, device=device, int8=int8)
        from .transformer_qa import TransformerPredictor
        return TransformerPredictor(path, device=device, int8=int8)
    return Predictor.from_checkpoint(path, device or "cpu", int8=int8)
