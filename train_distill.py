"""Неделя 13: дистилляция — большая модель (учитель) учит маленькую (ученик).

Учитель — наш rubert-base с «нет ответа» (177 млн параметров, ~0.8 с на вопрос на CPU).
Ученик — rubert-tiny2 (29 млн параметров, в ~20 раз быстрее).
Ученик учится не только на правильных ответах (как обычно), но и на «мнении» учителя:
для каждого места текста учитель говорит, с какой вероятностью там начинается и заканчивается ответ.
Эти «мягкие» вероятности содержат больше информации, чем один правильный ответ: например, что
«в 1911 году» и «1911» — почти одинаково хорошие ответы.

Сложность: у учителя и ученика РАЗНЫЕ словари (текст режется на разные кусочки), поэтому
вероятности учителя сначала переводятся в позиции символов текста, а потом собираются
на кусочки ученика (функция teacher_to_student).

    # дистилляция (в Colab, после обучения учителя)
    python train_distill.py --teacher checkpoints/rubert_base_cased_sberquad_noans
    # то же обучение ученика БЕЗ учителя — для честного сравнения
    python train_distill.py --alpha 1.0

Функция потерь: alpha·CE(правильный ответ) + (1 − alpha)·T²·KL(учитель ‖ ученик), T — «температура».
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from qa.metrics import evaluate
from qa.transformer_qa import META_FILE, TransformerPredictor, prepare_features
from train_transformer import our_examples, sberquad_examples, set_seed

ROOT = os.path.dirname(os.path.abspath(__file__))


def single_window(enc, n):
    """Индексы примеров, которые целиком поместились в одно окно (для них переносить вероятности просто)."""
    counts = np.bincount(np.array(enc["sample_map"]), minlength=n)
    return {i for i in range(n) if counts[i] == 1}


def ctx_bounds(enc, i):
    seq = enc.sequence_ids(i)
    c0 = seq.index(1)
    c1 = len(seq) - 1 - seq[::-1].index(1)
    return c0, c1


@torch.no_grad()
def teacher_probs(teacher, enc, rows, device, T, batch=64):
    """Для каждого окна учителя: вероятности начала/конца по токенам контекста и вероятность [CLS]."""
    keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
    out = {}
    for b in range(0, len(rows), batch):
        idx = rows[b:b + batch]
        inp = {k: torch.tensor([enc[k][i] for i in idx], device=device) for k in keys}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            o = teacher(**inp)
        S, E = o.start_logits.float().cpu().numpy(), o.end_logits.float().cpu().numpy()
        for j, i in enumerate(idx):
            c0, c1 = ctx_bounds(enc, i)
            pos = np.r_[0, np.arange(c0, c1 + 1)]                  # [CLS] + контекст
            ps = np.exp((S[j, pos] - S[j, pos].max()) / T); ps /= ps.sum()
            pe = np.exp((E[j, pos] - E[j, pos].max()) / T); pe /= pe.sum()
            offs = np.array(enc["offset_mapping"][i][c0:c1 + 1])
            out[enc["sample_map"][i]] = (offs[:, 0], offs[:, 1], ps[1:], pe[1:], ps[0], pe[0])
    return out


def teacher_to_student(tp, offs, c0, c1, length):
    """Переносит вероятности учителя (по его токенам) на токены ученика через позиции символов.
    Начало: вероятность токена учителя, который НАЧИНАЕТСЯ внутри токена ученика.
    Конец:  вероятность токена учителя, который ЗАКАНЧИВАЕТСЯ внутри токена ученика."""
    t_start, t_end, ps, pe, null_s, null_e = tp
    cs, ce = np.concatenate([[0.0], np.cumsum(ps)]), np.concatenate([[0.0], np.cumsum(pe)])
    order_e = np.argsort(t_end)
    t_end_sorted, ce_sorted = t_end[order_e], np.concatenate([[0.0], np.cumsum(pe[order_e])])
    st, en = np.zeros(length, np.float32), np.zeros(length, np.float32)
    st[0], en[0] = null_s, null_e
    for j in range(c0, c1 + 1):
        a, b = offs[j]
        lo, hi = np.searchsorted(t_start, a, "left"), np.searchsorted(t_start, b, "left")
        st[j] = cs[hi] - cs[lo]
        lo, hi = np.searchsorted(t_end_sorted, a, "right"), np.searchsorted(t_end_sorted, b, "right")
        en[j] = ce_sorted[hi] - ce_sorted[lo]
    st /= max(st.sum(), 1e-8)
    en /= max(en.sum(), 1e-8)
    return st, en


def build(stok, ttok, teacher, q, c, st, tx, args, device):
    enc = prepare_features(stok, q, c, st, tx, args.max_length, args.stride)
    n = len(q)
    keep = single_window(enc, n)
    soft = None
    if teacher is not None:
        tenc = prepare_features(ttok, q, c, None, None, args.max_length, args.stride)
        keep &= single_window(tenc, n)
        trows = [i for i in range(len(tenc["input_ids"])) if tenc["sample_map"][i] in keep]
        tp = teacher_probs(teacher, tenc, trows, device, args.temperature)
    rows = [i for i in range(len(enc["input_ids"])) if enc["sample_map"][i] in keep]
    keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
    data = {k: torch.tensor([enc[k][i] for i in rows]) for k in keys}
    data["start_positions"] = torch.tensor([enc["start_positions"][i] for i in rows])
    data["end_positions"] = torch.tensor([enc["end_positions"][i] for i in rows])
    if teacher is not None:
        S, E = [], []
        for i in rows:
            c0, c1 = ctx_bounds(enc, i)
            s, e = teacher_to_student(tp[enc["sample_map"][i]], enc["offset_mapping"][i], c0, c1, args.max_length)
            S.append(s); E.append(e)
        data["soft_start"] = torch.tensor(np.stack(S), dtype=torch.float16)
        data["soft_end"] = torch.tensor(np.stack(E), dtype=torch.float16)
    print(f"  примеров: {n} → в одно окно поместились {len(rows)}")
    return data


def kd_loss(logits, target, mask, T):
    logits = logits.float().masked_fill(~mask, -1e4)
    return F.kl_div(F.log_softmax(logits / T, -1), target.float(), reduction="batchmean") * T * T


def train_epochs(model, data, epochs, args, device, dev_eval=None, save=None, label=""):
    n = data["input_ids"].size(0)
    steps = math.ceil(n / args.batch) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    distill = "soft_start" in data and args.alpha < 1.0
    best, hist = -1.0, []
    for ep in range(1, epochs + 1):
        model.train()
        perm, total, t0 = torch.randperm(n), 0.0, time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            b = {k: v[idx].to(device) for k, v in data.items()}
            inp = {k: b[k] for k in ("input_ids", "attention_mask", "token_type_ids") if k in b}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                o = model(**inp, start_positions=b["start_positions"], end_positions=b["end_positions"])
            loss = o.loss
            if distill:
                mask = b["attention_mask"].bool()
                kd = kd_loss(o.start_logits, b["soft_start"], mask, args.temperature) + \
                    kd_loss(o.end_logits, b["soft_end"], mask, args.temperature)
                loss = args.alpha * loss + (1 - args.alpha) * kd / 2
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(idx)
        msg = f"[{label}] эпоха {ep}/{epochs} | loss {total / n:.3f} | {time.time() - t0:.0f} с"
        rec = {"stage": label, "epoch": ep, "loss": round(total / n, 4)}
        if dev_eval:
            m = dev_eval()
            rec.update(dev_F1=round(m["F1"], 2), dev_EM=round(m["EM"], 2))
            msg += f" | dev F1 {m['F1']:.1f}"
            if m["F1"] > best:
                best = m["F1"]; save(); msg += "  * сохранено"
        print(msg)
        hist.append(rec)
    return hist, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", help="папка обученной модели-учителя (не нужна при --alpha 1.0)")
    ap.add_argument("--student", default="cointegrated/rubert-tiny2")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "dataset_v3.json"))
    ap.add_argument("--out")
    ap.add_argument("--name")
    ap.add_argument("--alpha", type=float, default=0.5, help="вес обычной ошибки; 1.0 — без учителя")
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--sberquad", type=int, default=20000)
    ap.add_argument("--sberquad_epochs", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_length", type=int, default=384)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    set_seed(args.seed)
    if args.alpha < 1.0 and not args.teacher:
        raise SystemExit("Укажите --teacher (или --alpha 1.0 для обучения без учителя).")

    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    distill = args.alpha < 1.0
    short = args.student.rstrip("/").split("/")[-1].replace("-", "_")
    out = args.out or os.path.join(ROOT, "checkpoints", short + ("_distill" if distill else "_noans_nodistill"))
    name = args.name or (f"{args.student.split('/')[-1]}: дистилляция из rubert-base (нед. 13)" if distill
                         else f"{args.student.split('/')[-1]}: без учителя (нед. 13, для сравнения)")
    print(f"Ученик: {args.student} | учитель: {args.teacher if distill else '—'} | {device} | → {out}")

    stok = AutoTokenizer.from_pretrained(args.student)
    model = AutoModelForQuestionAnswering.from_pretrained(args.student).to(device)
    teacher = ttok = None
    if distill:
        ttok = AutoTokenizer.from_pretrained(args.teacher)
        teacher = AutoModelForQuestionAnswering.from_pretrained(args.teacher).to(device).eval()
    print(f"параметров ученика: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} млн")

    def save():
        os.makedirs(out, exist_ok=True)
        model.save_pretrained(out); stok.save_pretrained(out)
        with open(os.path.join(out, META_FILE), "w", encoding="utf-8") as f:
            json.dump({"name": name, "base_model": args.student, "teacher": args.teacher if distill else None,
                       "alpha": args.alpha, "temperature": args.temperature, "no_answer": True,
                       "max_length": args.max_length, "stride": args.stride, "sberquad": args.sberquad,
                       "seed": args.seed}, f, ensure_ascii=False, indent=1)

    dq, dc, _, da = our_examples(args.data, "dev", with_impossible=True)

    class _Live(TransformerPredictor):
        def __init__(self):
            self.tok, self.model, self.device = stok, model, device
            self.max_length, self.stride, self.max_answer_tokens = args.max_length, args.stride, 30

    def dev_eval():
        model.eval()
        outs = _Live().answer_many(list(zip(dc, dq)))
        return evaluate([o["answer"] if o["has_answer_score"] >= 0.5 else "" for o in outs], da)

    hist = []
    if args.sberquad:
        print(f"\nЭтап 1: SberQuAD ({args.sberquad} вопросов)")
        q, c, st, tx = sberquad_examples(args.sberquad, args.seed)
        data = build(stok, ttok, teacher, q, c, st, tx, args, device)
        h, _ = train_epochs(model, data, args.sberquad_epochs, args, device, label="SberQuAD")
        hist += h
        del data
    print("\nЭтап 2: наш датасет v3 (с вопросами без ответа)")
    q, c, st, tx = our_examples(args.data, "train", with_impossible=True)
    data = build(stok, ttok, teacher, q, c, st, tx, args, device)
    h, best = train_epochs(model, data, args.epochs, args, device, dev_eval=dev_eval, save=save,
                           label="датасет v3")
    hist += h
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", f"train_{os.path.basename(out)}.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=1)
    print(f"\nЛучший dev F1 (с «нет ответа», порог 0.5) = {best:.1f}. Модель: {out}")


if __name__ == "__main__":
    main()
