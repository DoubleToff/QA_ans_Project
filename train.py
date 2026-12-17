"""Обучение нейросетей недель 4–6 на датасете v2.

    python train.py --preset w4     # DrQA недели 4 (обучаемые эмбеддинги) — для сравнения
    python train.py --preset w5     # DrQA + Navec + char-CNN + леммы (неделя 5)
    python train.py --preset w6     # BiDAF (неделя 6)
    python train.py --preset all    # все три подряд

Любой параметр пресета можно переопределить: python train.py --preset w6 --hidden 96 --seed 3
Модели сохраняются в checkpoints/<preset>.pt, логи — в reports/train_<preset>.json.
Трансформер (неделя 8) обучается отдельно: train_transformer.py.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from qa.data import load_examples, Vocab, Featurizer
from qa.embeddings import CharVocab
from qa.metrics import evaluate
from qa.model import build_model
from qa.predictor import Predictor, save_checkpoint

ROOT = os.path.dirname(os.path.abspath(__file__))

PRESETS = {
    "w4": dict(name="DrQA (нед. 4)", arch="drqa", word_dim=64, use_navec=False, use_chars=False,
               n_feats=3, hidden=64, dropout=0.5, word_dropout=0.3, lr=2e-3),
    "w5": dict(name="DrQA + Navec + char-CNN + леммы (нед. 5)", arch="drqa", word_dim=0,
               use_navec=True, use_chars=True, n_feats=4, hidden=64, dropout=0.4,
               word_dropout=0.1, lr=2e-3),
    "w6": dict(name="BiDAF (нед. 6)", arch="bidaf", word_dim=0, use_navec=True, use_chars=True,
               n_feats=4, hidden=64, dropout=0.3, word_dropout=0.1, lr=2e-3),
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def eval_split(model, feat, examples):
    pred = Predictor(model, feat)
    spans = pred.predict_tokens([(ex.ctx_tokens, ex.q_tokens) for ex in examples])
    answers = [ex.context[ex.ctx_tokens[s][1]:ex.ctx_tokens[e][2]]
               for ex, (s, e, _) in zip(examples, spans)]
    return evaluate(answers, [ex.answer for ex in examples])


def train_one(preset, args):
    cfg = dict(PRESETS[preset])
    cfg["name"] += args.name_suffix
    for k in ("hidden", "dropout", "word_dropout", "lr"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    set_seed(args.seed)

    train = load_examples(args.data, "train")
    dev = load_examples(args.data, "dev")
    vocab = Vocab.build(train)
    chars = CharVocab.build(train) if cfg["use_chars"] else None
    feat = Featurizer(vocab, chars, cfg["use_navec"], cfg["n_feats"])
    model = build_model(dict(arch=cfg["arch"], vocab_size=len(vocab),
                             n_chars=len(chars) if chars else 0, word_dim=cfg["word_dim"],
                             use_navec=cfg["use_navec"], n_feats=cfg["n_feats"],
                             hidden=cfg["hidden"], dropout=cfg["dropout"]))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== {cfg['name']} ===")
    print(f"train {len(train)} | dev {len(dev)} вопросов | словарь {len(vocab)} | "
          f"обучаемых параметров {n_params:,}")

    # кэшируем признаки: при обучении меняется только word dropout, он применяется в batch()
    enc_train = [(feat.encode(ex.ctx_tokens, ex.q_tokens), ex) for ex in train]
    out = os.path.join(args.ckpt_dir, f"{preset}{args.tag}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    history, best, bad, t0 = [], -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(enc_train)
        total = 0.0
        for i in range(0, len(enc_train), args.batch):
            chunk = enc_train[i:i + args.batch]
            b = feat.batch([x for x, _ in chunk], word_dropout=cfg["word_dropout"])
            s_log, e_log = model(b)
            ys = torch.tensor([ex.start_tok for _, ex in chunk])
            ye = torch.tensor([ex.end_tok for _, ex in chunk])
            loss = F.cross_entropy(s_log, ys) + F.cross_entropy(e_log, ye)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(chunk)
        dv = eval_split(model, feat, dev)
        history.append({"epoch": epoch, "loss": round(total / len(train), 4),
                        "dev_EM": round(dv["EM"], 2), "dev_F1": round(dv["F1"], 2)})
        mark = ""
        if dv["F1"] > best:
            best, bad, mark = dv["F1"], 0, "  * сохранено"
            save_checkpoint(out, model, feat, {"name": cfg["name"], "preset": preset,
                                               "epoch": epoch, "dev": dv, "config": cfg,
                                               "seed": args.seed})
        else:
            bad += 1
        print(f"эпоха {epoch:3d} | loss {total / len(train):.3f} | dev EM {dv['EM']:5.1f} "
              f"F1 {dv['F1']:5.1f}{mark}")
        if bad >= args.patience:
            print(f"ранняя остановка: dev F1 не растёт {args.patience} эпох")
            break
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", f"train_{preset}{args.tag}_seed{args.seed}.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=1)
    print(f"готово за {time.time() - t0:.0f} с. Лучший dev F1 = {best:.1f} -> {out}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="w6", choices=list(PRESETS) + ["all"])
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "dataset_v2.json"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--word_dropout", type=float)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ckpt_dir", default=os.path.join(ROOT, "checkpoints"))
    ap.add_argument("--tag", default="", help="суффикс имени файла модели, например _aug → w6_aug.pt")
    ap.add_argument("--name_suffix", default="", help="добавка к названию модели в таблицах")
    args = ap.parse_args()
    for p in (PRESETS if args.preset == "all" else [args.preset]):
        train_one(p, args)


if __name__ == "__main__":
    main()
