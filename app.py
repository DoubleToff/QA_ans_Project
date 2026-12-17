"""Неделя 14: веб-интерфейс QA-агента (Gradio).

    python app.py              # откроется http://127.0.0.1:7860
    python app.py --share      # временная публичная ссылка (например, показать с телефона)

Вкладки:
  • «Вопрос по тексту» — вставьте текст или загрузите .txt/.pdf/.docx, задайте вопрос;
    ответ подсвечивается прямо в тексте.
  • «База документов» — загрузите несколько файлов, агент сам найдёт нужный документ (RAG).
  • «История» — все вопросы и ответы этой сессии.
  • «Результаты» — итоговые таблицы проекта (reports/FINAL_RESULTS.md).
"""
import argparse
import html
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # не отправлять статистику использования

import gradio as gr  # noqa: E402

from qa.documents import load_document  # noqa: E402
from qa.pipeline import QAPipeline, load_threshold
from qa.predictor import load_predictor
from qa.registry import ROOT, best_available_model, list_models
from qa.retrieval import PassageIndex

DEMO_TEXT = os.path.join(ROOT, "data", "demo_text.txt")
DEMO_DOCS = os.path.join(ROOT, "data", "demo_docs")
RESULTS_MD = os.path.join(ROOT, "reports", "FINAL_RESULTS.md")

_PIPES = {}


def get_pipe(model_path, int8, use_threshold):
    key = (model_path, bool(int8))
    if key not in _PIPES:
        _PIPES[key] = load_predictor(model_path, int8=int8)
    reader = _PIPES[key]
    return QAPipeline(reader, threshold=load_threshold(model_path) if use_threshold else None)


def highlight(text, span, window=700):
    """HTML: текст (или его кусок вокруг ответа) с подсвеченным ответом."""
    a, b = span if span else (0, 0)
    if b <= a:
        body = html.escape(text[:window * 2]) + ("…" if len(text) > window * 2 else "")
    else:
        lo, hi = max(0, a - window), min(len(text), b + window)
        body = ("…" if lo else "") + html.escape(text[lo:a]) + \
            f"<mark style='background:#ffe066;padding:1px 3px;border-radius:3px'><b>{html.escape(text[a:b])}</b></mark>" + \
            html.escape(text[b:hi]) + ("…" if hi < len(text) else "")
    return f"<div style='line-height:1.6;white-space:pre-wrap;font-size:15px'>{body}</div>"


def format_answer(out):
    if out.get("has_answer"):
        md = f"### ✅ {out['answer']}\n"
    else:
        md = "### ❔ В тексте нет ответа на этот вопрос\n"
        if out.get("rejected_answer"):
            md += f"_Самый вероятный фрагмент — «{out['rejected_answer']}», но модель в нём не уверена._\n"
    md += f"\n**Уверенность:** {out.get('has_answer_score', out.get('confidence', 0)):.2f}"
    if out.get("doc"):
        md += f"  \n**Документ:** {out['doc']}"
    if out.get("in_text") is False and out.get("has_answer"):
        md += "  \n⚠️ _Генеративная модель сформулировала ответ своими словами — дословно его в тексте нет._"
    return md


def model_choices():
    return [(f"{label}", path) for path, label in list_models()]


# ---------------------------------------------------------------- обработчики
def ask_text(text, file, question, model, int8, use_thr, history):
    if file:
        try:
            text = load_document(file)
        except Exception as e:
            return f"Ошибка чтения файла: {e}", "", history, history
    if not (text or "").strip() or not (question or "").strip():
        return "Введите текст (или загрузите файл) и вопрос.", "", history, history
    pipe = get_pipe(model, int8, use_thr)
    out = pipe.ask(text, question)
    history = (history or []) + [[question, out["answer"] or "нет ответа", os.path.basename(file) if file else "текст",
                                  pipe.reader.name]]
    return format_answer(out), highlight(text, out.get("char_span") if out.get("has_answer") else None), history, history


def build_index(files, use_demo):
    paths = list(files or [])
    if use_demo:
        paths += [os.path.join(DEMO_DOCS, f) for f in sorted(os.listdir(DEMO_DOCS))]
    named, errors = [], []
    for p in paths:
        try:
            named.append((os.path.basename(p), load_document(p)))
        except Exception as e:
            errors.append(f"{os.path.basename(p)}: {e}")
    if not named:
        return None, "Загрузите хотя бы один документ (.txt, .pdf, .docx) или отметьте демо-документы."
    idx = PassageIndex.from_texts(named)
    msg = f"Готово: {len(named)} документов, {len(idx.passages)} фрагментов.\n" + \
          "\n".join(f"• {n} — {len(t.split())} слов" for n, t in named)
    if errors:
        msg += "\nПропущены:\n" + "\n".join(errors)
    return idx, msg


def ask_base(index, question, model, int8, use_thr, history):
    if index is None:
        return "Сначала загрузите документы и нажмите «Построить базу».", "", history, history
    if not (question or "").strip():
        return "Введите вопрос.", "", history, history
    pipe = get_pipe(model, int8, use_thr)
    out = pipe.ask_collection(index, question)
    passage = out.get("passage", "")
    span = None
    if out.get("has_answer") and passage:
        p0 = next((p.start for p in index.passages if p.text == passage and p.doc == out.get("doc")), 0)
        a, b = out["char_span"]
        span = (a - p0, b - p0)
    cands = "\n".join(f"{k + 1}. **{c['doc']}** — «{c['answer'] or '—'}» (поиск {c['retrieval_score']:.2f}, ридер {c['has_answer_score']:.2f})"
                      for k, c in enumerate(out.get("candidates", [])))
    history = (history or []) + [[question, out["answer"] or "нет ответа", out.get("doc", ""), pipe.reader.name]]
    return format_answer(out) + "\n\n**Найденные фрагменты:**\n" + cands, highlight(passage, span), history, history


# ---------------------------------------------------------------- интерфейс
def build_ui():
    choices = model_choices()
    if not choices:
        raise SystemExit("Нет обученных моделей в checkpoints/. Обучите: python train.py --preset w6")
    with open(DEMO_TEXT, encoding="utf-8") as f:
        demo_text = f.read().strip()
    results = open(RESULTS_MD, encoding="utf-8").read() if os.path.exists(RESULTS_MD) else \
        "Итоговых результатов пока нет — запустите `python final_eval.py`."

    with gr.Blocks(title="QA-агент: ответы на вопросы по тексту") as demo:
        gr.Markdown("# 📖 QA-агент: ответы на вопросы по тексту\n"
                    "Задайте вопрос — агент найдёт ответ в тексте и подсветит его. "
                    "Если ответа в тексте нет, агент так и скажет.")
        with gr.Row():
            model = gr.Dropdown(choices=choices, value=best_available_model(), label="Модель", scale=3)
            int8 = gr.Checkbox(value=False, label="int8 (быстрее на CPU)", scale=1)
            use_thr = gr.Checkbox(value=True, label="Режим «нет ответа»", scale=1)
        history = gr.State([])
        index = gr.State(None)

        with gr.Tab("Вопрос по тексту"):
            with gr.Row():
                with gr.Column(scale=1):
                    text = gr.Textbox(value=demo_text, lines=10, label="Текст")
                    file = gr.File(label="…или документ (.txt, .pdf, .docx) — заменит текст",
                                   file_types=[".txt", ".pdf", ".docx"], type="filepath")
                    q1 = gr.Textbox(label="Вопрос", value="Какая река впадает в Каспий?")
                    b1 = gr.Button("Найти ответ", variant="primary")
                    gr.Examples([["Какая река впадает в Каспий?"], ["Берега скольких государств омывает море?"],
                                 ["Сколько стоит билет на паром через Каспий?"]], inputs=[q1])
                with gr.Column(scale=1):
                    a1 = gr.Markdown()
                    h1 = gr.HTML()
        with gr.Tab("База документов"):
            with gr.Row():
                with gr.Column(scale=1):
                    files = gr.File(label="Документы (.txt, .pdf, .docx)", file_count="multiple",
                                    file_types=[".txt", ".pdf", ".docx"], type="filepath")
                    use_demo = gr.Checkbox(value=True, label="Добавить демо-документы (3 файла: docx, pdf, txt)")
                    bidx = gr.Button("Построить базу")
                    status = gr.Textbox(label="База", lines=5, interactive=False)
                    q2 = gr.Textbox(label="Вопрос", value="Кто создал ядро Linux?")
                    b2 = gr.Button("Найти ответ", variant="primary")
                    gr.Examples([["Кто создал ядро Linux?"], ["Когда образовалось озеро Каинды?"],
                                 ["Как назывался первый сборник стихов Магжана Жумабаева?"]], inputs=[q2])
                with gr.Column(scale=1):
                    a2 = gr.Markdown()
                    h2 = gr.HTML()
        with gr.Tab("История"):
            hist = gr.Dataframe(headers=["Вопрос", "Ответ", "Источник", "Модель"], interactive=False, wrap=True)
        with gr.Tab("Результаты"):
            gr.Markdown(results)

        b1.click(ask_text, [text, file, q1, model, int8, use_thr, history], [a1, h1, history, hist])
        q1.submit(ask_text, [text, file, q1, model, int8, use_thr, history], [a1, h1, history, hist])
        bidx.click(build_index, [files, use_demo], [index, status])
        b2.click(ask_base, [index, q2, model, int8, use_thr, history], [a2, h2, history, hist])
        q2.submit(ask_base, [index, q2, model, int8, use_thr, history], [a2, h2, history, hist])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build_ui().launch(server_port=a.port, share=a.share)
