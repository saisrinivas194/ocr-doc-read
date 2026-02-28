#!/usr/bin/env python3
"""Create sample.png and sample.pdf for testing the OCR API (no external deps for PNG)."""
import os
import sys

# Add project root so we can use app deps if needed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_PNG = os.path.join(OUT_DIR, "sample.png")

def main():
    # Simple invoice-like image: white background, black text
    w, h = 400, 180
    img = Image.new("RGB", (w, h), color="white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        font = ImageFont.load_default()
    text = """INVOICE

Vendor: Acme Corp
Date: 2024-01-15
Invoice #: INV-001

Total: $1,250.00"""
    draw.text((20, 20), text, fill="black", font=font)
    img.save(SAMPLE_PNG)
    print(f"Created {SAMPLE_PNG}")

    # PDF if PyMuPDF available
    try:
        import fitz
        doc = fitz.open()
        page = doc.new_page(width=w, height=h)
        page.insert_text((20, 30), "INVOICE\n\nVendor: Acme Corp\nDate: 2024-01-15\nTotal: $1,250.00", fontsize=12)
        sample_pdf = os.path.join(OUT_DIR, "sample.pdf")
        doc.save(sample_pdf)
        doc.close()
        print(f"Created {sample_pdf}")
    except Exception as e:
        print(f"Skip PDF (install pymupdf): {e}")

if __name__ == "__main__":
    main()
