"""Неделя 7: сборка датасета v2.

Объединяет датасет v1 (dataset.json) и новые части (v2_parts/*.json) в dataset_v2.json,
проверяет разметку (каждый ответ — точная подстрока, на границах слов) и печатает статистику.

Запуск:  python data/build_dataset_v2.py
"""
import glob
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from qa.text_utils import tokenize  # noqa: E402

# Тексты v1 сохраняют своё разбиение (dev v1 остаётся dev).
# Test-выборка целиком состоит из новых текстов v2: на них не подбирались никакие параметры.


def check_doc(doc):
    errors = []
    ctx = doc["context"]
    toks = tokenize(ctx)
    starts, ends = {s for _, s, _ in toks}, {e for _, _, e in toks}
    seen_q = set()
    for qa in doc["qas"]:
        a, hint = qa["answer"], qa.get("hint")
        base = ctx.find(hint) if hint else 0
        if hint and base < 0:
            errors.append(f"hint не найден: {hint!r}")
            continue
        i = ctx.find(a, base)
        if i < 0:
            errors.append(f"ответ не найден: {a!r}")
            continue
        if i not in starts or i + len(a) not in ends:
            errors.append(f"ответ не на границах слов: {a!r}")
        if not hint and ctx.count(a) > 1:
            # ответ встречается несколько раз — модель всё равно учится на первом вхождении,
            # предупреждаем, чтобы разметчик проверил, то ли это место
            errors.append(f"[предупреждение] ответ встречается {ctx.count(a)} раза, нужен hint: {a!r}")
        if qa["question"] in seen_q:
            errors.append(f"дубликат вопроса: {qa['question']!r}")
        seen_q.add(qa["question"])
    return errors


def main():
    with open(os.path.join(HERE, "dataset.json"), encoding="utf-8") as f:
        v1 = json.load(f)["documents"]
    docs = []
    for d in v1:
        d = dict(d, source="v1_manual")
        docs.append(d)
    for path in sorted(glob.glob(os.path.join(HERE, "v2_parts", "*.json"))):
        with open(path, encoding="utf-8") as f:
            for d in json.load(f)["documents"]:
                d.setdefault("source", "v2_llm_checked")
                docs.append(d)

    ids = Counter(d["id"] for d in docs)
    fatal = [f"повтор id документа: {k}" for k, v in ids.items() if v > 1]
    for d in docs:
        for e in check_doc(d):
            (print if e.startswith("[предупреждение]") else fatal.append)(f"{d['id']}: {e}")
    if fatal:
        print("\n".join(fatal))
        sys.exit(f"\nНайдено ошибок: {len(fatal)} — исправьте разметку.")

    out = {"version": "v2 (week 7)",
           "description": "v1 (ручная разметка) + v2 (вопросы сгенерированы LLM и проверены вручную). "
                          "Разбиение train/dev/test по документам.",
           "documents": docs}
    with open(os.path.join(HERE, "dataset_v2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    stat = Counter()
    for d in docs:
        stat[(d["split"], "docs")] += 1
        stat[(d["split"], "qas")] += len(d["qas"])
    print(f"{'split':8s}{'текстов':>9s}{'вопросов':>10s}")
    for sp in ("train", "dev", "test"):
        print(f"{sp:8s}{stat[(sp, 'docs')]:9d}{stat[(sp, 'qas')]:10d}")
    print(f"{'всего':8s}{len(docs):9d}{sum(len(d['qas']) for d in docs):10d}")


if __name__ == "__main__":
    main()
