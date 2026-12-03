"""Part C mini-benchmark: how well do two extraction tools handle the client's file types?

Makes 4 sample files (PDF recap with a table, PowerPoint deck, Excel rate sheet, scanned
invoice image), runs each tool on each file, and checks whether key facts survived.

    pip install docling pymupdf4llm pillow reportlab python-pptx openpyxl
    python research/extraction_test.py
"""

import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).parent / "samples"
OUT.mkdir(exist_ok=True)

# facts we expect each tool to recover from each file
EXPECT = {
    "recap.pdf": ["SoundWave Pro", "55,000", "Stagecraft Lights", "52,000"],
    "deck.pptx": ["Pharma launch", "7:30 PM", "medical-legal"],
    "rates.xlsx": ["Royal Rajputana Tents", "120000", "Minimum 2 days"],
    "invoice_scan.png": ["INV-2025-0412", "27AABCS1234F1Z5", "1,10,000"],
}


def make_samples():
    from openpyxl import Workbook
    from pptx import Presentation
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Table
    from reportlab.lib.styles import getSampleStyleSheet

    styles = getSampleStyleSheet()
    SimpleDocTemplate(str(OUT / "recap.pdf"), pagesize=A4).build([
        Paragraph("Event Recap: Product Launch, Jaipur (March 2025)", styles["Title"]),
        Paragraph("Sound was handled by SoundWave Pro at Rs 55,000 per day after negotiation.", styles["Normal"]),
        Table([["Vendor", "Category", "Day rate (Rs)"], ["SoundWave Pro", "Sound", "55,000"],
               ["Stagecraft Lights", "Lighting", "52,000"]]),
    ])

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Pharma launch: what we learned"
    slide.placeholders[1].text = "Agenda starts 7:30 PM, after clinic hours\nAll content needs medical-legal sign-off"
    deck.save(OUT / "deck.pptx")

    wb = Workbook()
    ws = wb.active
    ws.append(["Vendor", "City", "Category", "Day rate", "Notes"])
    ws.append(["Royal Rajputana Tents", "Jaipur", "Fabrication", 120000, "Minimum 2 days"])
    wb.save(OUT / "rates.xlsx")

    # a fake scanned invoice: text drawn on an image, slightly rotated and blurred
    img = Image.new("RGB", (1240, 700), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 34)
    except OSError:
        font = ImageFont.load_default(size=34)
    for i, line in enumerate(["TAX INVOICE", "Invoice No: INV-2025-0412", "SoundWave Pro, Jaipur",
                              "GSTIN: 27AABCS1234F1Z5", "Sound services, 2 days", "Total: Rs 1,10,000"]):
        draw.text((80, 60 + i * 95), line, fill="black", font=font)
    img.rotate(1.5, fillcolor="white").filter(ImageFilter.GaussianBlur(0.8)).save(OUT / "invoice_scan.png")


def run_docling(path):
    from docling.document_converter import DocumentConverter
    return DocumentConverter().convert(str(path)).document.export_to_markdown()


def run_pymupdf4llm(path):
    import pymupdf4llm
    return pymupdf4llm.to_markdown(str(path))


def score(text, facts):
    normalised = text.replace(",", "").replace(" ", "").lower()
    found = [f for f in facts if f.replace(",", "").replace(" ", "").lower() in normalised]
    return f"{len(found)}/{len(facts)}"


def main():
    make_samples()
    print(f"{'file':<18}{'tool':<14}{'facts found':<13}{'seconds':<9}note")
    for name, facts in EXPECT.items():
        for tool, fn in (("docling", run_docling), ("pymupdf4llm", run_pymupdf4llm)):
            start = time.time()
            try:
                text = fn(OUT / name)
                note = text.strip().replace("\n", " ")[:60]
                result = score(text, facts)
            except Exception as error:  # a tool that can't open a format is a result too
                result, note = "error", f"{type(error).__name__}: {str(error)[:60]}"
            print(f"{name:<18}{tool:<14}{result:<13}{time.time() - start:<9.1f}{note}")


if __name__ == "__main__":
    main()
