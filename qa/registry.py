"""Какие обученные модели лежат в checkpoints/ и какую брать по умолчанию."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "checkpoints")


def list_models():
    """[(путь, короткое описание)] — сначала трансформеры, потом модели недель 6, 5, 4."""
    out = []
    if os.path.isdir(CKPT_DIR):
        tr = [d for d in os.listdir(CKPT_DIR) if os.path.exists(os.path.join(CKPT_DIR, d, "config.json"))]
        # самые сильные первыми: «нет ответа» > SberQuAD > base; генеративные — после экстрактивных
        tr.sort(key=lambda d: ("_gen" in d, "noans" not in d, "base" not in d, "aug" not in d,
                               "sberquad" not in d, d))
        out += [(os.path.join(CKPT_DIR, d), d) for d in tr]
    for n, label in (("w6_aug", "BiDAF + перефразы (нед. 9)"), ("w6", "BiDAF (нед. 6)"),
                     ("w5", "DrQA + Navec (нед. 5)"), ("w4", "DrQA (нед. 4)")):
        p = os.path.join(CKPT_DIR, f"{n}.pt")
        if os.path.exists(p):
            out.append((p, label))
    return out


def best_available_model():
    """Если есть итоговая оценка (reports/final_results.json) — модель с лучшим общим F1
    в режиме «нет ответа» (самый близкий к реальной работе сценарий). Иначе — по порядку list_models."""
    models = list_models()
    if not models:
        raise SystemExit("Не найдено ни одной обученной модели. Обучите: python train.py --preset w6")
    res = os.path.join(ROOT, "reports", "final_results.json")
    if os.path.exists(res):
        import json
        with open(res, encoding="utf-8") as f:
            evals = [m for m in json.load(f).get("models", []) if not m.get("int8") and "no_answer" in m]
        have = {os.path.normpath(os.path.relpath(p, ROOT)): p for p, _ in models}
        evals = [m for m in evals if os.path.normpath(m["path"]) in have]
        if evals:
            best = max(evals, key=lambda m: m["no_answer"]["overall_F1"])
            return have[os.path.normpath(best["path"])]
    return models[0][0]
