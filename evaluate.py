"""Сравнение всех моделей проекта на одной выборке.

    python evaluate.py                    # test-выборка, все найденные модели
    python evaluate.py --split dev
    python evaluate.py --models checkpoints/w6.pt checkpoints/rubert_tiny2

Модели ищутся автоматически: checkpoints/w4.pt, w5.pt, w6.pt и папки трансформеров в checkpoints/.
Таблица печатается и сохраняется в reports/results_<split>.json (+ разбор ответов по вопросам).
"""
import argparse
import glob
import json
import os
import time
from collections import defaultdict

from qa import baseline
from qa.data import load_examples
from qa.metrics import evaluate, exact_match, f1_score
from qa.predictor import load_predictor

ROOT = os.path.dirname(os.path.abspath(__file__))

QTYPES = [("когда", "Когда / в каком году"), ("кто", "Кто / кем"), ("где", "Где / куда / откуда"),
          ("сколько", "Сколько / какова величина"), ("какой", "Какой / что"), ("почему", "Почему / зачем / как")]


def qtype(q):
    q = q.lower()
    if q.startswith("когда") or "в каком году" in q or "с какого года" in q:
        return "когда"
    if q.startswith(("кто", "кем", "кого", "чьё", "чей", "чьи", "по чьему")):
        return "кто"
    if q.startswith(("где", "куда", "откуда")) or "на берегу" in q:
        return "где"
    if q.startswith(("сколько", "из скольких", "во сколько", "на сколько", "каков", "какова", "какой был", "какой длины")):
        return "сколько"
    if q.startswith(("почему", "зачем", "как ", "для чего", "чем отлич")):
        return "почему"
    return "какой"


def default_models():
    paths = [p for p in (os.path.join(ROOT, "checkpoints", f"{n}.pt") for n in ("w4", "w5", "w6"))
             if os.path.exists(p)]
    paths += sorted(d for d in glob.glob(os.path.join(ROOT, "checkpoints", "*"))
                    if os.path.isdir(d) and os.path.exists(os.path.join(d, "config.json")))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "dataset_v2.json"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--show", type=int, default=0, help="сколько примеров ответов напечатать")
    args = ap.parse_args()

    exs = load_examples(args.data, args.split)
    golds = [e.answer for e in exs]
    pairs = [(e.context, e.question) for e in exs]
    systems = {"Бейзлайн (эвристика, нед. 3)":
               [baseline.answer(c, q)["answer"] for c, q in pairs]}
    timing = {}
    for path in (args.models or default_models()):
        pred = load_predictor(path)
        pred.answer(*pairs[0])                     # прогрев: загрузка Navec/лемматизатора не входит в замер
        t = time.time()
        systems[pred.name] = [o["answer"] for o in pred.answer_many(pairs)]
        timing[pred.name] = (time.time() - t) / len(pairs) * 1000

    note = {"test": "не участвовали ни в обучении, ни в выборе параметров",
            "dev": "по ним выбиралась лучшая эпоха", "train": "обучающая выборка"}.get(args.split, "")
    print(f"\nВыборка: {args.split} — {len(exs)} вопросов, "
          f"{len({e.context for e in exs})} текстов ({note})\n")
    print(f"{'Модель':44s}{'EM':>7s}{'F1':>7s}{'мс/вопрос':>11s}")
    print("-" * 69)
    table = {}
    for name, ans in systems.items():
        m = evaluate(ans, golds)
        by_type = defaultdict(list)
        for a, ex in zip(ans, exs):
            by_type[qtype(ex.question)].append(f1_score(a, ex.answer))
        m["F1_by_type"] = {k: round(100 * sum(v) / len(v), 1) for k, v in by_type.items()}
        table[name] = m
        ms = f"{timing[name]:.1f}" if name in timing else "—"
        print(f"{name:44s}{m['EM']:7.1f}{m['F1']:7.1f}{ms:>11s}")

    counts = defaultdict(int)
    for ex in exs:
        counts[qtype(ex.question)] += 1
    print("\nF1 по типам вопросов:")
    hdr = "".join(f"{label.split(' /')[0]:>10s}" for k, label in QTYPES if counts[k])
    print(f"{'':44s}{hdr}")
    print(f"{'(вопросов)':44s}" + "".join(f"{counts[k]:10d}" for k, _ in QTYPES if counts[k]))
    for name, m in table.items():
        print(f"{name[:43]:44s}" + "".join(f"{m['F1_by_type'].get(k, 0):10.1f}"
                                           for k, _ in QTYPES if counts[k]))

    rows = []
    for i, ex in enumerate(exs):
        rows.append({"id": ex.qid, "question": ex.question, "gold": ex.answer,
                     **{name: ans[i] for name, ans in systems.items()}})
    if args.show:
        last = list(systems)[-1]
        print(f"\nПримеры ответов ({last}):")
        for r in rows[: args.show]:
            ok = "✓" if exact_match(r[last], r["gold"]) else ("~" if f1_score(r[last], r["gold"]) > 0 else "✗")
            print(f" {ok} {r['question']}\n     эталон: {r['gold']} | модель: {r[last]}")

    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", f"results_{args.split}.json"), "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "n": len(exs), "metrics": table, "ms_per_question": timing,
                   "predictions": rows}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
