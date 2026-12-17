"""Неделя 11: генеративный QA (seq2seq-модель T5).

В отличие от экстрактивных моделей (недели 4–8), которые ВЫДЕЛЯЮТ ответ в тексте,
T5 ПИШЕТ ответ сама, слово за словом:
    вход:  "вопрос: Сколько государств омывает море? контекст: Каспийское море омывает берега пяти государств…"
    выход: "пять"   (а экстрактивная модель вернула бы «пяти государств»)

Плюс: ответ можно сформулировать своими словами (другая форма слова, короткая выжимка).
Минус: модель может «придумать» то, чего нет в тексте, поэтому для каждого ответа проверяем,
встречается ли он в тексте (поле in_text) — так видно, где модель перефразировала, а где выдумала.
Если ответа в тексте нет, модель обучена писать «нет ответа».
"""
import json
import os
import re

import numpy as np
import torch

from .predictor import sentence_of

META_FILE = "qa_meta.json"
NO_ANSWER = "нет ответа"
MAX_INPUT = 512
MAX_TARGET = 48


def make_input(question, context):
    return f"вопрос: {question} контекст: {context}"


def locate(answer, context):
    """Ищет ответ в тексте (без учёта регистра и ё/е) — для подсветки и проверки «не выдумал ли»."""
    if not answer:
        return None
    norm = lambda s: s.lower().replace("ё", "е")
    i = norm(context).find(norm(answer))
    if i >= 0:
        return i, i + len(answer)
    # частичное совпадение: самое длинное слово ответа
    words = sorted(re.findall(r"\w+", answer), key=len, reverse=True)
    for w in words[:1]:
        if len(w) >= 4:
            j = norm(context).find(norm(w[:-2]) if len(w) > 5 else norm(w))
            if j >= 0:
                return j, j + len(w)
    return None


class GenerativePredictor:
    def __init__(self, path, device=None, int8=False, num_beams=2):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.device = "cpu" if int8 else (device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSeq2SeqLM.from_pretrained(path).eval()
        if int8:
            model = torch.quantization.quantize_dynamic(model.cpu(), {torch.nn.Linear}, dtype=torch.qint8)
        self.model = model.to(self.device)
        meta = {}
        if os.path.exists(os.path.join(path, META_FILE)):
            with open(os.path.join(path, META_FILE), encoding="utf-8") as f:
                meta = json.load(f)
        self.meta, self.path = meta, path
        self.name = meta.get("name", f"T5 ({os.path.basename(path.rstrip('/'))})") + (" [int8]" if int8 else "")
        self.num_beams = num_beams
        self.generative = True

    @torch.no_grad()
    def answer_many(self, pairs, batch_size=8):
        res = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            enc = self.tok([make_input(q, c) for c, q in chunk], max_length=MAX_INPUT,
                           truncation=True, padding=True, return_tensors="pt").to(self.device)
            out = self.model.generate(**enc, max_new_tokens=MAX_TARGET, num_beams=self.num_beams,
                                      output_scores=True, return_dict_in_generate=True)
            texts = self.tok.batch_decode(out.sequences, skip_special_tokens=True)
            if getattr(out, "sequences_scores", None) is not None:
                conf = torch.exp(out.sequences_scores).float().cpu().numpy()
            else:
                tr = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
                conf = torch.exp(tr.float().mean(-1)).cpu().numpy()
            for (c, _), t, p in zip(chunk, texts, conf):
                t = t.strip()
                no_ans = (not t) or t.lower().strip(" .") == NO_ANSWER
                span = None if no_ans else locate(t, c)
                res.append({"answer": "" if no_ans else t,
                            "confidence": float(p),
                            "has_answer_score": float(1 - p) if no_ans else float(p),
                            "in_text": bool(span) and c.lower().replace("ё", "е").find(
                                t.lower().replace("ё", "е")) >= 0,
                            "sentence": sentence_of(c, span[0]) if span else "",
                            "char_span": span or (0, 0)})
        return res

    def answer(self, context, question):
        if not context.strip() or not question.strip():
            return {"answer": "", "confidence": 0.0, "has_answer_score": 0.0, "sentence": "",
                    "char_span": (0, 0)}
        return self.answer_many([(context, question)])[0]
