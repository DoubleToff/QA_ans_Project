"""Неделя 10: датасет v3 = v2 + вопросы без ответа (v3_unanswerable.json).

Вопрос без ответа хранится как {"question": ..., "answer": "", "is_impossible": true}.
Запуск:  python data/build_dataset_v3.py   (сначала нужен dataset_v2.json — data/build_dataset_v2.py)
"""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    with open(os.path.join(HERE, "dataset_v2.json"), encoding="utf-8") as f:
        v2 = json.load(f)
    with open(os.path.join(HERE, "v3_unanswerable.json"), encoding="utf-8") as f:
        unans = json.load(f)["questions"]
    ids = {d["id"] for d in v2["documents"]}
    missing = ids - set(unans)
    extra = set(unans) - ids
    if missing or extra:
        sys.exit(f"Нет вопросов без ответа для: {sorted(missing)}; лишние id: {sorted(extra)}")
    stat = Counter()
    for d in v2["documents"]:
        known = {qa["question"] for qa in d["qas"]}
        for q in unans[d["id"]]:
            if q in known:
                sys.exit(f"{d['id']}: вопрос без ответа совпадает с обычным: {q}")
            d["qas"].append({"question": q, "answer": "", "is_impossible": True})
        stat[(d["split"], "ans")] += sum(not qa.get("is_impossible") for qa in d["qas"])
        stat[(d["split"], "imp")] += len(unans[d["id"]])
        stat[(d["split"], "docs")] += 1
    v2["version"] = "v3 (week 10)"
    v2["description"] = v2["description"] + " Неделя 10: добавлены вопросы без ответа (is_impossible)."
    with open(os.path.join(HERE, "dataset_v3.json"), "w", encoding="utf-8") as f:
        json.dump(v2, f, ensure_ascii=False, indent=1)
    print(f"{'split':8s}{'текстов':>9s}{'с ответом':>11s}{'без ответа':>12s}")
    for sp in ("train", "dev", "test"):
        print(f"{sp:8s}{stat[(sp,'docs')]:9d}{stat[(sp,'ans')]:11d}{stat[(sp,'imp')]:12d}")


if __name__ == "__main__":
    main()
