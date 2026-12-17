"""Неделя 15: итоговая оценка всех моделей проекта по всем сценариям.

    python final_eval.py                          # все найденные модели, все проверки
    python final_eval.py --models checkpoints/w6.pt checkpoints/rubert_base_cased_sberquad_noans
    python final_eval.py --no-int8 --no-full-read # быстрее (без квантизации и полного чтения)

Проверки (все — на текстах, которые модели не видели при обучении):
  1. test         — 87 вопросов с ответом (как на неделях 6–8)
  2. test_hard    — те же вопросы, перефразированные синонимами (неделя 9)
  3. no_answer    — test + 24 вопроса без ответа; порог «нет ответа» подбирается на dev (неделя 10)
  4. long_docs    — тот же вопрос, но его текст спрятан в длинном документе из 10 текстов (неделя 9)
  5. rag          — вопрос по всей базе из 68 текстов: поиск фрагментов + чтение (неделя 12)
  6. speed/size   — скорость на CPU и размер модели, обычная и int8-версия (неделя 13)

Результаты: reports/final_results.json и таблицы reports/FINAL_RESULTS.md.
Подобранные пороги «нет ответа» сохраняются в checkpoints/thresholds.json (их использует агент).
"""
import argparse
import glob
import io
import json
import os
import random
import time

import torch

from qa import baseline
from qa.data import load_documents, load_hard, load_items
from qa.documents import split_passages
from qa.metrics import exact_match, f1_score
from qa.pipeline import QAPipeline, save_threshold
from qa.predictor import load_predictor
from qa.retrieval import PassageIndex
from evaluate import QTYPES, qtype

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "dataset_v3.json")
HARD = os.path.join(ROOT, "data", "test_hard.json")


# ---------------------------------------------------------------- вспомогательное
def scores(preds, golds):
    n = max(len(golds), 1)
    return {"EM": round(100 * sum(exact_match(p, g) for p, g in zip(preds, golds)) / n, 1),
            "F1": round(100 * sum(f1_score(p, g) for p, g in zip(preds, golds)) / n, 1), "n": len(golds)}


def discover_models():
    paths = [p for p in (os.path.join(ROOT, "checkpoints", f"{n}.pt") for n in ("w4", "w5", "w6", "w6_aug"))
             if os.path.exists(p)]
    paths += sorted(d for d in glob.glob(os.path.join(ROOT, "checkpoints", "*"))
                    if os.path.isdir(d) and os.path.exists(os.path.join(d, "config.json")))
    return paths


def model_size_mb(pred, path, int8):
    if int8 or not os.path.exists(path):
        buf = io.BytesIO()
        torch.save(pred.model.state_dict(), buf)
        return buf.tell() / 2 ** 20
    if os.path.isfile(path):
        return os.path.getsize(path) / 2 ** 20
    return sum(os.path.getsize(f) for f in glob.glob(os.path.join(path, "*"))
               if f.endswith((".safetensors", ".bin"))) / 2 ** 20


def calibrate(scores_, golds, answers):
    """Порог has_answer_score, при котором общий F1 (вопросы с ответом и без) максимален."""
    best_t, best_f = 0.0, -1.0
    for t in sorted(set([0.0] + scores_)):
        preds = [a if s >= t else "" for a, s in zip(answers, scores_)]
        f = sum(f1_score(p, g) for p, g in zip(preds, golds)) / len(golds)
        if f > best_f:
            best_t, best_f = t, f
    return best_t


def build_long_docs(seed=13, n_texts=10):
    """Каждый test-текст прячем среди 9 случайных других текстов — получается документ ~2–3 страницы."""
    docs = load_documents(DATA, "all")
    rnd = random.Random(seed)
    out = {}
    for d in [x for x in docs if x["split"] == "test"]:
        others = rnd.sample([x for x in docs if x["id"] != d["id"]], n_texts - 1)
        parts = others + [d]
        rnd.shuffle(parts)
        out[d["id"]] = "\n\n".join(p["context"] for p in parts)
    return out


def rag_index():
    docs = load_documents(DATA, "all")
    return PassageIndex.from_texts([(d["id"], d["context"]) for d in docs])


def retrieval_eval(index, items, ks=(1, 3, 5)):
    """Доля вопросов, для которых фрагмент с правильным ответом нашёлся среди k первых."""
    res = {}
    for method in ("bm25", "dense", "hybrid"):
        hits = {k: 0 for k in ks}
        for it in items:
            found = index.search(it.question, k=max(ks), method=method)
            for k in ks:
                if any(p.doc == it.doc_id and it.answer in p.text for p, _ in found[:k]):
                    hits[k] += 1
        res[method] = {f"recall@{k}": round(100 * hits[k] / len(items), 1) for k in ks}
    return res


# ---------------------------------------------------------------- основная оценка одной модели
def eval_model(pred, path, suites, args, index, long_docs):
    r = {"name": pred.name, "path": os.path.relpath(path, ROOT)}
    gen = getattr(pred, "generative", False)
    test = suites["test"]

    t0 = time.time()
    outs = pred.answer_many([(i.context, i.question) for i in test])
    r["ms_per_question"] = round((time.time() - t0) / len(test) * 1000, 1)
    r["test"] = scores([o["answer"] for o in outs], [i.answer for i in test])
    by = {}
    for o, i in zip(outs, test):
        by.setdefault(qtype(i.question), []).append(f1_score(o["answer"], i.answer))
    r["test_F1_by_type"] = {k: round(100 * sum(v) / len(v), 1) for k, v in by.items()}
    if gen:
        r["test"]["answer_found_in_text_%"] = round(
            100 * sum(o.get("in_text", False) for o in outs if o["answer"]) / max(1, sum(bool(o["answer"]) for o in outs)), 1)
    print(f"  test        F1 {r['test']['F1']:5.1f}   ({r['ms_per_question']} мс/вопрос)")

    hard = suites["test_hard"]
    outs = pred.answer_many([(i.context, i.question) for i in hard])
    r["test_hard"] = scores([o["answer"] for o in outs], [i.answer for i in hard])
    print(f"  test_hard   F1 {r['test_hard']['F1']:5.1f}")

    # --- «нет ответа»
    dev, tst = suites["dev_all"], suites["test_all"]
    d_out = pred.answer_many([(i.context, i.question) for i in dev])
    t_out = pred.answer_many([(i.context, i.question) for i in tst])
    if gen:
        thr = None
        preds = [o["answer"] for o in t_out]
    else:
        thr = calibrate([o["has_answer_score"] for o in d_out], [i.answer for i in dev],
                        [o["answer"] for o in d_out])
        preds = [o["answer"] if o["has_answer_score"] >= thr else "" for o in t_out]
        save_threshold(path, thr)
    golds = [i.answer for i in tst]
    has = [k for k, g in enumerate(golds) if g]
    no = [k for k, g in enumerate(golds) if not g]
    r["no_answer"] = {
        "threshold": None if thr is None else round(thr, 4),
        "overall_F1": scores(preds, golds)["F1"],
        "HasAns_F1": scores([preds[k] for k in has], [golds[k] for k in has])["F1"],
        "NoAns_acc": round(100 * sum(not preds[k] for k in no) / len(no), 1),
        "overall_F1_without_threshold": scores([o["answer"] for o in t_out], golds)["F1"],
    }
    print(f"  no_answer   общий F1 {r['no_answer']['overall_F1']:5.1f} | с ответом F1 "
          f"{r['no_answer']['HasAns_F1']:5.1f} | «нет ответа» верно {r['no_answer']['NoAns_acc']:5.1f}%")

    # --- длинные документы
    pipe = QAPipeline(pred, threshold=None, top_k=3)
    lp = [pipe.ask(long_docs[i.doc_id], i.question, retrieval=True)["answer"] for i in test]
    r["long_docs"] = {"retrieve_top3_F1": scores(lp, [i.answer for i in test])["F1"]}
    if args.full_read:
        t0 = time.time()
        lp2 = [pipe.ask(long_docs[i.doc_id], i.question, retrieval=False)["answer"] for i in test]
        r["long_docs"]["read_all_F1"] = scores(lp2, [i.answer for i in test])["F1"]
        r["long_docs"]["read_all_s_per_question"] = round((time.time() - t0) / len(test), 2)
    print(f"  long_docs   F1 {r['long_docs']}")

    # --- RAG по всей базе
    rp = [pipe.ask_collection(index, i.question) for i in test]
    r["rag"] = {"F1": scores([o["answer"] for o in rp], [i.answer for i in test])["F1"],
                "right_doc_%": round(100 * sum(o.get("doc") == i.doc_id for o, i in zip(rp, test) if o["answer"])
                                   / max(1, sum(bool(o["answer"]) for o in rp)), 1)}
    print(f"  rag         F1 {r['rag']['F1']:5.1f} | ответ из нужного текста {r['rag']['right_doc_%']}%")

    r["size_mb"] = round(model_size_mb(pred, path, False), 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--no-int8", dest="int8", action="store_false")
    ap.add_argument("--no-full-read", dest="full_read", action="store_false",
                    help="не читать длинные документы целиком (медленно для BERT на CPU)")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    args = ap.parse_args()

    suites = {"test": load_items(DATA, "test", "answerable"),
              "test_hard": load_hard(DATA, HARD),
              "dev_all": load_items(DATA, "dev", "all"),
              "test_all": load_items(DATA, "test", "all")}
    long_docs = build_long_docs()
    index = rag_index()
    print(f"База для RAG: {len({p.doc for p in index.passages})} текстов → {len(index.passages)} фрагментов")
    results = {"device": "cuda" if torch.cuda.is_available() else "cpu",
               "sizes": {k: len(v) for k, v in suites.items()},
               "long_doc_words": round(sum(len(t.split()) for t in long_docs.values()) / len(long_docs)),
               "retrieval": retrieval_eval(index, suites["test"]), "models": [],
               "type_counts": {k: sum(qtype(i.question) == k for i in suites["test"]) for k, _ in QTYPES}}
    print("Поиск (доля вопросов, где нужный фрагмент в top-k):", results["retrieval"])

    test, hard = suites["test"], suites["test_hard"]
    results["baseline"] = {
        "test": scores([baseline.answer(i.context, i.question)["answer"] for i in test], [i.answer for i in test]),
        "test_hard": scores([baseline.answer(i.context, i.question)["answer"] for i in hard], [i.answer for i in hard])}

    for path in (args.models or discover_models()):
        variants = [False, True] if args.int8 else [False]
        for int8 in variants:
            try:
                pred = load_predictor(path, int8=int8)
            except Exception as e:                       # квантизация может быть недоступна на платформе
                print(f"[пропуск] {path} int8={int8}: {e}")
                continue
            print(f"\n=== {pred.name} ===")
            if int8:
                # неделя 13: int8 работает только на CPU, поэтому скорость сравниваем честно —
                # обе версии (обычная и int8) на CPU на одних и тех же 30 вопросах
                sub = [(i.context, i.question) for i in test[:30]]
                fp = load_predictor(path, device="cpu")
                fp.answer_many(sub[:2])
                t0 = time.time(); fp.answer_many(sub); ms_fp = (time.time() - t0) / len(sub) * 1000
                size_fp = model_size_mb(fp, path, False)
                del fp
                pred.answer_many(sub[:2])
                t0 = time.time(); pred.answer_many(sub); ms_q = (time.time() - t0) / len(sub) * 1000
                outs = pred.answer_many([(i.context, i.question) for i in test])
                rec = {"name": pred.name, "path": os.path.relpath(path, ROOT), "int8": True,
                       "test": scores([o["answer"] for o in outs], [i.answer for i in test]),
                       "cpu_ms_fp32": round(ms_fp, 1), "cpu_ms_int8": round(ms_q, 1),
                       "size_mb_fp32": round(size_fp, 1), "size_mb": round(model_size_mb(pred, path, True), 1)}
                results["models"].append(rec)
                print(f"  int8: test F1 {rec['test']['F1']} | CPU {ms_fp:.1f} → {ms_q:.1f} мс/вопрос | "
                      f"{rec['size_mb_fp32']} → {rec['size_mb']} МБ")
            else:
                results["models"].append(dict(eval_model(pred, path, suites, args, index, long_docs), int8=False))
            del pred

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "final_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    md = render_markdown(results)
    with open(os.path.join(args.out, "FINAL_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md)


def render_markdown(R):
    full = [m for m in R["models"] if not m.get("int8")]
    L = [f"# Итоговые результаты (неделя 15)\n",
         f"Устройство: {R['device']}. Вопросов: test {R['sizes']['test']}, test_hard {R['sizes']['test_hard']}, "
         f"test с вопросами без ответа {R['sizes']['test_all']} (порог подбирается на dev, {R['sizes']['dev_all']} вопросов). "
         f"Длинный документ — в среднем {R['long_doc_words']} слов.\n",
         "## 1. Точность на test и на перефразированных вопросах (F1 / EM)\n",
         "| Модель | test F1 | test EM | перефразы F1 | перефразы EM |", "|---|---|---|---|---|",
         f"| Бейзлайн (нед. 3) | {R['baseline']['test']['F1']} | {R['baseline']['test']['EM']} | "
         f"{R['baseline']['test_hard']['F1']} | {R['baseline']['test_hard']['EM']} |"]
    for m in full:
        L.append(f"| {m['name']} | {m['test']['F1']} | {m['test']['EM']} | {m['test_hard']['F1']} | {m['test_hard']['EM']} |")
    types = [(k, lab.split(" /")[0]) for k, lab in QTYPES]
    counts = R.get("type_counts", {})
    L += ["\nF1 на test по типам вопросов (в скобках — число вопросов):\n",
          "| Модель | " + " | ".join(f"{lab} ({counts.get(k, 0)})" for k, lab in types) + " |",
          "|---|" + "---|" * len(types)]
    for m in full:
        L.append(f"| {m['name']} | " + " | ".join(str(m["test_F1_by_type"].get(k, "—")) for k, _ in types) + " |")
    L += ["\n## 2. Вопросы без ответа (test: 87 с ответом + 24 без)\n",
          "| Модель | порог | общий F1 | F1 на вопросах с ответом | «нет ответа» распознано | общий F1 без порога |",
          "|---|---|---|---|---|---|"]
    for m in full:
        n = m["no_answer"]
        thr = "решает сама" if n["threshold"] is None else n["threshold"]
        L.append(f"| {m['name']} | {thr} | {n['overall_F1']} | {n['HasAns_F1']} | {n['NoAns_acc']}% | {n['overall_F1_without_threshold']} |")
    L += ["\n## 3. Длинные документы и поиск по базе (RAG)\n",
          "| Модель | длинный док.: поиск top-3 → чтение, F1 | длинный док.: чтение целиком, F1 | база 68 текстов: F1 | ответ из нужного текста |",
          "|---|---|---|---|---|"]
    for m in full:
        ld = m["long_docs"]
        L.append(f"| {m['name']} | {ld['retrieve_top3_F1']} | {ld.get('read_all_F1', '—')} | {m['rag']['F1']} | {m['rag']['right_doc_%']}% |")
    L += ["\nКачество поиска (доля test-вопросов, для которых фрагмент с ответом найден среди первых k):\n",
          "| Метод | recall@1 | recall@3 | recall@5 |", "|---|---|---|---|"]
    names = {"bm25": "BM25 (по словам)", "dense": "Navec (по смыслу)", "hybrid": "Гибрид 0.7·BM25 + 0.3·Navec"}
    for k, v in R["retrieval"].items():
        L.append(f"| {names[k]} | {v['recall@1']}% | {v['recall@3']}% | {v['recall@5']}% |")
    L += ["\n## 4. Скорость и размер: обычная модель и int8 (неделя 13)\n",
          "Скорость — на CPU, одни и те же 30 вопросов. F1 — на всём test.\n",
          "| Модель | F1 обычная | F1 int8 | CPU мс/вопрос обычная | CPU мс/вопрос int8 | размер, МБ обычная | размер, МБ int8 |",
          "|---|---|---|---|---|---|---|"]
    fulls = {m["path"]: m for m in full}
    for m in [x for x in R["models"] if x.get("int8")]:
        f = fulls.get(m["path"], {})
        L.append(f"| {f.get('name', m['name'])} | {f.get('test', {}).get('F1', '—')} | {m['test']['F1']} | "
                 f"{m['cpu_ms_fp32']} | {m['cpu_ms_int8']} | {m['size_mb_fp32']} | {m['size_mb']} |")
    L += ["", f"Скорость в разделе 1 (на {R['device']}): " +
          ", ".join(f"{m['name']} — {m['ms_per_question']} мс/вопрос" for m in full)]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
