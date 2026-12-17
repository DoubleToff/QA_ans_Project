"""Неделя 12: как выбирать ответ среди нескольких найденных фрагментов (подбор на dev-выборке).

Сравниваются правила: только уверенность ридера; только лучший фрагмент поиска;
уверенность ридера × (оценка поиска / лучшая)^p для p = 1, 2, 4. Режимы: база из 68 текстов (RAG)
и длинный документ из 10 текстов. Итог (BiDAF, dev): правило с p = 4 не хуже остальных — оно и
используется в qa/pipeline.py (RETRIEVAL_POWER).

    python experiments/rag_selection.py [--model checkpoints/w6.pt]
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from final_eval import DATA, rag_index, scores  # noqa: E402
from qa.data import load_documents, load_items  # noqa: E402
from qa.documents import split_passages  # noqa: E402
from qa.pipeline import QAPipeline  # noqa: E402
from qa.predictor import load_predictor  # noqa: E402
from qa.retrieval import PassageIndex  # noqa: E402

RULES = {"только ридер": lambda c: c["has_answer_score"],
         "только поиск": lambda c: c["retrieval_score"],
         "ридер × поиск^1": lambda c: c["has_answer_score"] * c["rn"],
         "ридер × поиск^2": lambda c: c["has_answer_score"] * c["rn"] ** 2,
         "ридер × поиск^4": lambda c: c["has_answer_score"] * c["rn"] ** 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/w6.pt")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    pipe = QAPipeline(load_predictor(a.model), top_k=a.k)
    dev = load_items(DATA, "dev", "answerable")
    idx = rag_index()
    docs = load_documents(DATA, "all")
    rnd = random.Random(13)
    long_docs = {}
    for d in [x for x in docs if x["split"] == "dev"]:
        parts = rnd.sample([x for x in docs if x["id"] != d["id"]], 9) + [d]
        rnd.shuffle(parts)
        long_docs[d["id"]] = "\n\n".join(p["context"] for p in parts)
    modes = {"база 68 текстов": lambda it: pipe.ask_collection(idx, it.question)["candidates"],
             "длинный документ": lambda it: pipe._read(it.question, PassageIndex(
                 split_passages(long_docs[it.doc_id])).search(it.question, k=a.k))["candidates"]}
    print(f"{'правило':20s}" + "".join(f"{m:>20s}" for m in modes))
    cands = {m: [f(it) for it in dev] for m, f in modes.items()}
    for name, rule in RULES.items():
        row = []
        for m in modes:
            preds = []
            for cs in cands[m]:
                rmax = max(c["retrieval_score"] for c in cs) or 1
                for c in cs:
                    c["rn"] = c["retrieval_score"] / rmax
                preds.append(max(cs, key=rule)["answer"])
            row.append(scores(preds, [i.answer for i in dev])["F1"])
        print(f"{name:20s}" + "".join(f"{v:20.1f}" for v in row))


if __name__ == "__main__":
    main()
