"""QA-агент (неделя 15, итоговая версия): ответы на вопросы по тексту, файлу или базе документов.

По умолчанию берётся лучшая из обученных моделей (BERT с «нет ответа» → BERT → BiDAF …).
Веб-интерфейс того же агента: python app.py

Примеры:
  python agent.py                                    # демо-текст, интерактивный режим
  python agent.py --file отчёт.pdf                   # свой документ: .txt, .pdf или .docx любой длины
  python agent.py --collection папка_с_документами   # вопросы по всем документам папки (RAG)
  python agent.py --file статья.docx -q "Когда …?"   # один вопрос и выход
  python agent.py --model checkpoints/w6.pt          # выбрать модель
  python agent.py --int8                             # квантованная модель (быстрее на CPU)
  python agent.py --no-threshold                     # отвечать всегда, без «нет ответа»

Команды в интерактивном режиме:
  :текст        — вставить новый текст (завершить пустой строкой)
  :файл ПУТЬ    — загрузить документ (.txt / .pdf / .docx)
  :база ПАПКА   — загрузить папку документов и спрашивать по всем сразу
  :показать     — показать текущий текст
  :сравнить     — вкл/выкл ответ бейзлайна рядом
  :выход        — завершить
"""
import argparse
import glob
import os
import sys

from qa import baseline
from qa.documents import load_document
from qa.pipeline import QAPipeline, load_threshold
from qa.predictor import load_predictor
from qa.registry import ROOT, best_available_model
from qa.retrieval import PassageIndex

DEMO_TEXT = os.path.join(ROOT, "data", "demo_text.txt")
DOC_EXT = (".txt", ".pdf", ".docx", ".md")


def load_collection(folder):
    files = sorted(f for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
                   if f.lower().endswith(DOC_EXT))
    named = []
    for f in files:
        try:
            named.append((os.path.relpath(f, folder), load_document(f)))
        except Exception as e:
            print(f"  [пропуск] {f}: {e}")
    if not named:
        raise ValueError(f"В папке {folder} нет документов .txt/.pdf/.docx")
    return PassageIndex.from_texts(named), len(named)


class QAAgent:
    def __init__(self, model=None, int8=False, use_threshold=True, compare=False):
        path = model or best_available_model()
        if not os.path.exists(path):
            sys.exit(f"Модель не найдена: {path}")
        self.reader = load_predictor(path, int8=int8)
        thr = load_threshold(path) if use_threshold else None
        self.pipe = QAPipeline(self.reader, threshold=thr)
        self.compare = compare
        self.context, self.index = "", None

    def set_text(self, text):
        self.context, self.index = text.strip(), None

    def set_collection(self, index):
        self.index, self.context = index, ""

    def ask(self, question):
        if self.index is not None:
            out = self.pipe.ask_collection(self.index, question)
        elif self.context:
            out = self.pipe.ask(self.context, question)
        else:
            return {"answer": "", "has_answer": False, "confidence": 0.0, "note": "Текст не загружен."}
        if self.compare and self.context:
            out["baseline"] = baseline.answer(self.context, question)["answer"]
        return out


def print_answer(out):
    if out.get("note"):
        print(f"  {out['note']}")
        return
    if out["has_answer"]:
        print(f"  Ответ:       {out['answer']}")
    else:
        print("  Ответ:       в тексте нет ответа на этот вопрос")
        if out.get("rejected_answer"):
            print(f"               (самый вероятный фрагмент «{out['rejected_answer']}» — слишком неуверенно)")
    print(f"  Уверенность: {out.get('has_answer_score', out.get('confidence', 0)):.2f}")
    if out.get("doc"):
        print(f"  Документ:    {out['doc']}")
    if out.get("sentence") and out["has_answer"]:
        print(f"  Источник:    {out['sentence']}")
    if "baseline" in out:
        print(f"  Бейзлайн:    {out['baseline']}")


def read_multiline():
    print("Вставьте текст, завершите пустой строкой:")
    lines = []
    for line in sys.stdin:
        if not line.strip():
            break
        lines.append(line)
    return "".join(lines)


def main():
    ap = argparse.ArgumentParser(description="QA-агент: ответы на вопросы по тексту")
    ap.add_argument("--file", "--text", dest="file", help="документ .txt / .pdf / .docx")
    ap.add_argument("--collection", help="папка с документами — вопросы по всей базе")
    ap.add_argument("-q", "--question", help="задать один вопрос и выйти")
    ap.add_argument("--model", "--ckpt", dest="model", help="файл .pt или папка трансформера")
    ap.add_argument("--int8", action="store_true", help="квантованная модель (неделя 13)")
    ap.add_argument("--no-threshold", dest="threshold", action="store_false",
                    help="не говорить «нет ответа», всегда выдавать лучший фрагмент")
    ap.add_argument("--compare", action="store_true", help="показывать ответ бейзлайна")
    args = ap.parse_args()

    agent = QAAgent(args.model, args.int8, args.threshold, args.compare)
    if args.collection:
        idx, n = load_collection(args.collection)
        agent.set_collection(idx)
        loaded = f"база: {n} документов, {len(idx.passages)} фрагментов"
    else:
        path = args.file or DEMO_TEXT
        agent.set_text(load_document(path))
        loaded = f"текст: {os.path.basename(path)}, {len(agent.context.split())} слов"

    if args.question:
        print_answer(agent.ask(args.question))
        return

    thr = agent.pipe.threshold
    print(f"QA-агент (неделя 15). Модель: {agent.reader.name}")
    print("Режим «нет ответа»: " + ("решает сама модель" if agent.pipe.generative else
          (f"порог {thr:.2f}" if thr is not None else "выключен")))
    print("Команды: :текст :файл :база :показать :сравнить :выход")
    print(f"Загружено — {loaded}. Задайте вопрос.\n")
    while True:
        try:
            line = input("Вопрос> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (":выход", ":q", ":quit"):
            break
        try:
            if line == ":текст":
                agent.set_text(read_multiline()); print("Текст обновлён.\n"); continue
            if line.startswith(":файл"):
                agent.set_text(load_document(line[len(":файл"):].strip().strip('"')))
                print(f"Документ загружен ({len(agent.context.split())} слов).\n"); continue
            if line.startswith(":база"):
                idx, n = load_collection(line[len(":база"):].strip().strip('"'))
                agent.set_collection(idx); print(f"База загружена: {n} документов.\n"); continue
        except (OSError, ValueError) as e:
            print(f"Ошибка: {e}\n"); continue
        if line == ":показать":
            print(agent.context or "(загружена база документов)", "\n"); continue
        if line == ":сравнить":
            agent.compare = not agent.compare
            print(f"Сравнение с бейзлайном: {'вкл' if agent.compare else 'выкл'}\n"); continue
        print_answer(agent.ask(line))
        print()


if __name__ == "__main__":
    main()
