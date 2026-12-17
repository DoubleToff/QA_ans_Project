"""Создаёт демо-документы для недель 9 и 12 (data/demo_docs/): .docx, .pdf и .txt из текстов датасета.

Нужно только для пересоздания файлов (pip install reportlab python-docx); сами файлы уже в архиве.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "demo_docs")
GROUPS = {
    "Природа Казахстана.docx": ["charyn", "kolsai", "aral_sea", "balkhash", "snow_leopard", "eagle_hunting"],
    "История и культура.pdf": ["satpaev", "abai", "al_farabi", "kazakh_khanate", "magzhan", "korkyt", "nauryz", "dombra"],
    "Технологии.txt": ["python", "linux", "git", "databases", "cpu", "smartphone", "internet_history", "cybersecurity"],
}


def main():
    docs = {d["id"]: d for d in json.load(open(os.path.join(HERE, "dataset_v3.json"), encoding="utf-8"))["documents"]}
    os.makedirs(OUT, exist_ok=True)
    for fname, ids in GROUPS.items():
        path = os.path.join(OUT, fname)
        if fname.endswith(".txt"):
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n\n".join(f"{docs[i]['title']}\n\n{docs[i]['context']}" for i in ids))
        elif fname.endswith(".docx"):
            import docx
            d = docx.Document()
            d.add_heading(fname[:-5], 0)
            for i in ids:
                d.add_heading(docs[i]["title"], 1)
                d.add_paragraph(docs[i]["context"])
            d.save(path)
        else:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import ParagraphStyle
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
            from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
            pdfmetrics.registerFont(TTFont("DejaVu", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
            body = ParagraphStyle("b", fontName="DejaVu", fontSize=11, leading=15)
            head = ParagraphStyle("h", fontName="DejaVu", fontSize=14, leading=20, spaceBefore=10)
            story = [Paragraph(fname[:-4], ParagraphStyle("t", fontName="DejaVu", fontSize=18, leading=24))]
            for i in ids:
                story += [Paragraph(docs[i]["title"], head), Paragraph(docs[i]["context"], body), Spacer(1, 6)]
            SimpleDocTemplate(path, pagesize=A4).build(story)
        print("создан", path)


if __name__ == "__main__":
    main()
