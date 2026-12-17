"""Неделя 11: дообучение генеративной модели T5 отвечать на вопросы по тексту.

Нужен доступ к huggingface.co — запускайте в Google Colab (notebooks/final_colab.ipynb).

    # ruT5-base: сначала часть SberQuAD, потом наш датасет v3 (с вопросами без ответа)
    python train_generative.py --model ai-forever/ruT5-base --sberquad 20000

    # если ruT5 недоступна — многоязычная mT5
    python train_generative.py --model google/mt5-small --sberquad 20000 --lr 5e-4

Вход модели:  "вопрос: … контекст: …"   Выход: текст ответа или «нет ответа».
Результат: checkpoints/<модель>_gen/ — его понимают agent.py, app.py и final_eval.py.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from qa.data import load_documents
from qa.generative import META_FILE, MAX_INPUT, MAX_TARGET, NO_ANSWER, GenerativePredictor, make_input
from qa.metrics import evaluate

ROOT = os.path.dirname(os.path.abspath(__file__))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def our_pairs(path, split):
    src, tgt = [], []
    for d in load_documents(path, split):
        for qa in d["qas"]:
            src.append((d["context"], qa["question"]))
            tgt.append(NO_ANSWER if qa.get("is_impossible") else qa["answer"])
    return src, tgt


def sberquad_pairs(n, seed):
    from datasets import load_dataset
    ds = None
    for name in ("kuznetsoffandrey/sberquad", "sberquad"):
        try:
            ds = load_dataset(name, split="train")
            break
        except Exception as e:
            err = e
    if ds is None:
        raise SystemExit(f"Не удалось загрузить SberQuAD: {err}\nЗапустите с --sberquad 0.")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    src, tgt = [], []
    for i in idx:
        r = ds[i]
        if not r["answers"]["text"]:
            continue
        # ответ должен попасть в первые ~MAX_INPUT токенов входа, иначе модель его не увидит
        if r["answers"]["answer_start"][0] > 1400:
            continue
        src.append((r["context"], r["question"])); tgt.append(r["answers"]["text"][0])
        if len(src) >= n:
            break
    return src, tgt


def encode(tok, src, tgt):
    enc = tok([make_input(q, c) for c, q in src], max_length=MAX_INPUT, truncation=True,
              padding="max_length", return_tensors="pt")
    lab = tok(text_target=tgt, max_length=MAX_TARGET, truncation=True, padding="max_length",
              return_tensors="pt")["input_ids"]
    lab[lab == tok.pad_token_id] = -100
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": lab}


def train_epochs(model, data, epochs, args, device, dev_eval=None, save=None, label=""):
    n = data["input_ids"].size(0)
    steps = math.ceil(n / args.batch) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    best, hist = -1.0, []
    for ep in range(1, epochs + 1):
        model.train()
        perm, total, t0 = torch.randperm(n), 0.0, time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            b = {k: v[idx].to(device) for k, v in data.items()}
            loss = model(**b).loss          # T5 обучаем в fp32: в fp16 он нестабилен
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += loss.item() * len(idx)
        msg = f"[{label}] эпоха {ep}/{epochs} | loss {total / n:.3f} | {time.time() - t0:.0f} с"
        rec = {"stage": label, "epoch": ep, "loss": round(total / n, 4)}
        if dev_eval:
            m = dev_eval()
            rec.update(dev_F1=round(m["F1"], 2), dev_EM=round(m["EM"], 2))
            msg += f" | dev EM {m['EM']:.1f} F1 {m['F1']:.1f}"
            if m["F1"] > best:
                best = m["F1"]; save(); msg += "  * сохранено"
        print(msg)
        hist.append(rec)
    return hist, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ai-forever/ruT5-base")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "dataset_v3.json"))
    ap.add_argument("--out")
    ap.add_argument("--name")
    ap.add_argument("--sberquad", type=int, default=20000)
    ap.add_argument("--sberquad_epochs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    set_seed(args.seed)

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    short = args.model.rstrip("/").split("/")[-1].replace("-", "_")
    out = args.out or os.path.join(ROOT, "checkpoints", short + "_gen")
    name = args.name or f"{args.model.rstrip('/').split('/')[-1]} генеративная (нед. 11)"
    print(f"Модель: {args.model} | устройство: {device} | сохранение: {out}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)
    print(f"параметров: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} млн")

    def save():
        os.makedirs(out, exist_ok=True)
        model.save_pretrained(out); tok.save_pretrained(out)
        with open(os.path.join(out, META_FILE), "w", encoding="utf-8") as f:
            json.dump({"name": name, "base_model": args.model, "sberquad": args.sberquad,
                       "seed": args.seed, "generative": True}, f, ensure_ascii=False, indent=1)

    dev_src, dev_tgt = our_pairs(args.data, "dev")
    dev_gold = ["" if t == NO_ANSWER else t for t in dev_tgt]

    class _Live(GenerativePredictor):
        def __init__(self):
            self.tok, self.model, self.device, self.num_beams = tok, model, device, 1
            self.generative = True

    def dev_eval():
        model.eval()
        preds = [o["answer"] for o in _Live().answer_many(dev_src, batch_size=16)]
        return evaluate(preds, dev_gold)

    hist = []
    if args.sberquad:
        print(f"\nЭтап 1: SberQuAD ({args.sberquad} вопросов)")
        src, tgt = sberquad_pairs(args.sberquad, args.seed)
        h, _ = train_epochs(model, encode(tok, src, tgt), args.sberquad_epochs, args, device,
                            label="SberQuAD")
        hist += h
        m = dev_eval()
        print(f"после SberQuAD: dev EM {m['EM']:.1f} F1 {m['F1']:.1f}")
    print("\nЭтап 2: наш датасет v3 (с вопросами без ответа)")
    src, tgt = our_pairs(args.data, "train")
    print(f"{len(src)} примеров ({sum(t == NO_ANSWER for t in tgt)} без ответа)")
    h, best = train_epochs(model, encode(tok, src, tgt), args.epochs, args, device,
                           dev_eval=dev_eval, save=save, label="датасет v3")
    hist += h
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", f"train_{os.path.basename(out)}.json"), "w",
              encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=1)
    print(f"\nЛучший dev F1 = {best:.1f}. Модель: {out}")


if __name__ == "__main__":
    main()
