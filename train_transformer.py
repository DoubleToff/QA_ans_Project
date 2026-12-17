"""Неделя 8: дообучение предобученного трансформера на задаче ответов на вопросы.

Нужен доступ к huggingface.co (модель скачивается автоматически). Проще всего — Google Colab
с GPU: см. notebooks/week8_colab.ipynb. На CPU rubert-tiny2 тоже обучается (~10–20 минут).

Примеры:
    # базовый вариант: только наш датасет v2
    python train_transformer.py

    # двухэтапное обучение: сначала SberQuAD (50 000 вопросов), потом наш датасет
    python train_transformer.py --sberquad 50000

    # более крупная модель (лучше качество, нужен GPU)
    python train_transformer.py --model DeepPavlov/rubert-base-cased --batch 16 --sberquad 50000

    # неделя 10: обучение с вопросами без ответа (датасет v3) — модель учится говорить «нет ответа»
    python train_transformer.py --model DeepPavlov/rubert-base-cased --sberquad 45000 --sberquad_epochs 2 \
        --data data/dataset_v3.json --no_answer --epochs 3 --lr 3e-5

Результат сохраняется в папку checkpoints/<имя модели>/ — её понимают agent.py и evaluate.py.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from qa.data import find_answer, load_documents
from qa.metrics import evaluate
from qa.transformer_qa import META_FILE, TransformerPredictor, prepare_features

ROOT = os.path.dirname(os.path.abspath(__file__))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def our_examples(path, split, with_impossible=False):
    """Вопросы с ответом; with_impossible=True — плюс вопросы без ответа (ответ "", start = -1)."""
    q, c, st, tx = [], [], [], []
    for d in load_documents(path, split):
        for qa in d["qas"]:
            if qa.get("is_impossible"):
                if with_impossible:
                    q.append(qa["question"]); c.append(d["context"]); tx.append(""); st.append(-1)
                continue
            q.append(qa["question"]); c.append(d["context"]); tx.append(qa["answer"])
            st.append(find_answer(d["context"], qa["answer"], qa.get("hint")))
    return q, c, st, tx


def sberquad_examples(n, seed):
    """SberQuAD — русский аналог SQuAD (~45 тыс. вопросов по статьям Википедии)."""
    from datasets import load_dataset
    ds, err = None, None
    for name in ("kuznetsoffandrey/sberquad", "sberquad"):
        try:
            ds = load_dataset(name, split="train")
            break
        except Exception as e:          # разные версии библиотеки datasets хранят его под разными именами
            err = e
    if ds is None:
        raise SystemExit(f"Не удалось загрузить SberQuAD: {err}\nЗапустите без --sberquad.")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    q, c, st, tx = [], [], [], []
    for i in idx[:n]:
        r = ds[i]
        if not r["answers"]["text"]:
            continue
        q.append(r["question"]); c.append(r["context"])
        tx.append(r["answers"]["text"][0]); st.append(r["answers"]["answer_start"][0])
    return q, c, st, tx


def to_tensors(enc):
    keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
    t = {k: torch.tensor(enc[k]) for k in keys}
    t["start_positions"] = torch.tensor(enc["start_positions"])
    t["end_positions"] = torch.tensor(enc["end_positions"])
    return t


def run_epochs(model, data, epochs, args, device, dev_eval=None, label=""):
    n = data["input_ids"].size(0)
    steps = math.ceil(n / args.batch) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, history = -1.0, []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total, t0 = 0.0, time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            b = {k: v[idx].to(device) for k, v in data.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**b).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(idx)
        msg = f"[{label}] эпоха {ep}/{epochs} | loss {total / n:.3f} | {time.time() - t0:.0f} с"
        rec = {"stage": label, "epoch": ep, "loss": round(total / n, 4)}
        if dev_eval is not None:
            m = dev_eval()
            rec.update(dev_EM=round(m["EM"], 2), dev_F1=round(m["F1"], 2))
            msg += f" | dev EM {m['EM']:.1f} F1 {m['F1']:.1f}"
            rec["saved"] = m["F1"] > best
            if rec["saved"]:
                best = m["F1"]
                msg += "  * сохранено"
        print(msg)
        history.append(rec)
        if dev_eval is not None and rec["saved"]:
            args._save()
    return history, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cointegrated/rubert-tiny2",
                    help="имя модели на huggingface.co или путь к локальной папке")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "dataset_v2.json"))
    ap.add_argument("--out", help="папка для сохранения (по умолчанию checkpoints/<модель>)")
    ap.add_argument("--name", help="название модели в таблицах")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_length", type=int, default=384)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--sberquad", type=int, default=0,
                    help="сколько вопросов SberQuAD использовать на первом этапе (0 — не использовать)")
    ap.add_argument("--sberquad_epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save_stage1", help="сохранить модель после этапа SberQuAD в эту папку — "
                                           "чтобы потом дообучить её на другом варианте нашего датасета без повтора SberQuAD")
    ap.add_argument("--no_answer", action="store_true",
                    help="неделя 10: учить на вопросах без ответа (нужен датасет v3)")
    args = ap.parse_args()
    set_seed(args.seed)

    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    short = args.model.rstrip("/").split("/")[-1].replace("-", "_")
    out = args.out or os.path.join(ROOT, "checkpoints", short + ("_sberquad" if args.sberquad else "")
                                   + ("_noans" if args.no_answer else ""))
    name = args.name or f"{args.model.rstrip('/').split('/')[-1]}" + \
        (" + SberQuAD" if args.sberquad else "") + \
        (" + «нет ответа» (нед. 10)" if args.no_answer else " (нед. 8)")
    print(f"Модель: {args.model} | устройство: {device} | сохранение: {out}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(device)
    print(f"параметров: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} млн")

    def save():
        os.makedirs(out, exist_ok=True)
        model.save_pretrained(out)
        tok.save_pretrained(out)
        with open(os.path.join(out, META_FILE), "w", encoding="utf-8") as f:
            json.dump({"name": name, "base_model": args.model, "max_length": args.max_length,
                       "stride": args.stride, "sberquad": args.sberquad, "seed": args.seed,
                       "no_answer": args.no_answer, "data": os.path.basename(args.data)},
                      f, ensure_ascii=False, indent=1)
    args._save = save

    dev_q, dev_c, _, dev_a = our_examples(args.data, "dev", with_impossible=args.no_answer)

    class _Live(TransformerPredictor):           # предиктор поверх модели, которая сейчас учится
        def __init__(self):
            self.tok, self.model, self.device = tok, model, device
            self.max_length, self.stride, self.max_answer_tokens = args.max_length, args.stride, 30

    def dev_eval():
        """dev F1; с --no_answer — общий F1 по вопросам с ответом и без (порог 0.5, как в SQuAD 2.0)."""
        model.eval()
        outs = _Live().answer_many(list(zip(dev_c, dev_q)))
        if args.no_answer:
            preds = [o["answer"] if o["has_answer_score"] >= 0.5 else "" for o in outs]
        else:
            preds = [o["answer"] for o in outs]
        return evaluate(preds, dev_a)

    history = []
    if args.sberquad:
        print(f"\nЭтап 1: SberQuAD ({args.sberquad} вопросов)")
        q, c, st, tx = sberquad_examples(args.sberquad, args.seed)
        data = to_tensors(prepare_features(tok, q, c, st, tx, args.max_length, args.stride))
        h, _ = run_epochs(model, data, args.sberquad_epochs, args, device, label="SberQuAD")
        history += h
        m = dev_eval()
        print(f"после SberQuAD, до нашего датасета: dev EM {m['EM']:.1f} F1 {m['F1']:.1f}")
        history.append({"stage": "after_sberquad", "dev_EM": m["EM"], "dev_F1": m["F1"]})
        if args.save_stage1:
            model.save_pretrained(args.save_stage1); tok.save_pretrained(args.save_stage1)
            print(f"модель после SberQuAD сохранена: {args.save_stage1}")

    label = os.path.basename(args.data).replace(".json", "").replace("dataset_", "датасет ")
    print(f"\nЭтап 2: наш {label}" if args.sberquad else f"\nОбучение на: {label}")
    q, c, st, tx = our_examples(args.data, "train", with_impossible=args.no_answer)
    data = to_tensors(prepare_features(tok, q, c, st, tx, args.max_length, args.stride))
    print(f"{len(q)} вопросов → {data['input_ids'].size(0)} окон")
    h, best = run_epochs(model, data, args.epochs, args, device, dev_eval=dev_eval, label=label)
    history += h
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", f"train_{os.path.basename(out)}.json"), "w",
              encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=1)
    print(f"\nЛучший dev F1 = {best:.1f}. Модель: {out}")
    print("Сравнение со всеми моделями на test:  python evaluate.py")


if __name__ == "__main__":
    main()
