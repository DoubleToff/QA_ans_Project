"""Неделя 9 (аугментация): датасет v3_aug = v3 + перефразированные обучающие вопросы.

Для каждого обучающего вопроса с ответом добавляется ещё одна формулировка другими словами
(data/paraphrases/*.json), с тем же ответом. Модель видит один ответ, спрошенный по-разному, и учится
меньше опираться на дословное совпадение слов вопроса и текста.
Перефразируются только тексты train; dev и test не меняются.

Запуск:  python data/build_dataset_v3_aug.py   (нужен dataset_v3.json)
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    with open(os.path.join(HERE, "dataset_v3.json"), encoding="utf-8") as f:
        data = json.load(f)
    para = {}
    for p in sorted(glob.glob(os.path.join(HERE, "paraphrases", "*.json"))):
        with open(p, encoding="utf-8") as f:
            para.update(json.load(f)["questions"])
    added, errors = 0, []
    for d in data["documents"]:
        if d["split"] != "train":
            continue
        ans = [qa for qa in d["qas"] if not qa.get("is_impossible")]
        ps = para.get(d["id"])
        if ps is None or len(ps) != len(ans):
            errors.append(f"{d['id']}: перефраз {0 if ps is None else len(ps)}, вопросов {len(ans)}")
            continue
        existing = {qa["question"] for qa in d["qas"]}
        for qa, p in zip(ans, ps):
            if p in existing:
                errors.append(f"{d['id']}: перефраз совпадает с исходным вопросом: {p}")
                continue
            new = {"question": p, "answer": qa["answer"], "augmented": True}
            if "hint" in qa:
                new["hint"] = qa["hint"]
            d["qas"].append(new)
            added += 1
    if errors:
        sys.exit("\n".join(errors))
    data["version"] = "v3_aug (week 9 augmentation)"
    with open(os.path.join(HERE, "dataset_v3_aug.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"Добавлено перефразированных обучающих вопросов: {added}")


if __name__ == "__main__":
    main()
