"""
DOCX Generator Module
Creates formatted Word documents from analyzed text blocks.
Applies heading styles, bold/italic formatting, alignment, and paragraph structure.
"""

from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from typing import List, Dict, Any
import io


def generate_docx(text_blocks: List[Dict[str, Any]], title: str = "Converted Document") -> io.BytesIO:
    """
    Generate a formatted .docx file from analyzed text blocks.
    Returns a BytesIO object containing the document.
    """
    doc = Document()

    # Set default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(11)

    # Add document title
    doc.add_heading(title, level=0)

    current_paragraph = None

    for block in text_blocks:
        text = block['text'].strip()
        if not text:
            continue

        is_heading = block.get('is_heading', False)
        is_bold = block.get('is_bold', False)
        alignment = block.get('alignment', 'left')
        new_paragraph = block.get('new_paragraph', True)
        font_size_cat = block.get('font_size_category', 'normal')

        if is_heading:
            # Add as heading
            heading_level = 1 if font_size_cat == 'large' else 2
            para = doc.add_heading(text, level=heading_level)
            set_paragraph_alignment(para, alignment)
            current_paragraph = None

        elif new_paragraph or current_paragraph is None:
            # Start a new paragraph
            para = doc.add_paragraph()
            set_paragraph_alignment(para, alignment)

            run = para.add_run(text)
            apply_run_formatting(run, is_bold, font_size_cat)
            current_paragraph = para

        else:
            # Continue existing paragraph (same paragraph, add space + text)
            run = current_paragraph.add_run(' ' + text)
            apply_run_formatting(run, is_bold, font_size_cat)

    # If document is empty, add a note
    if len(doc.paragraphs) <= 1:
        doc.add_paragraph(
            "No text could be extracted from the image. "
            "This may be due to image quality or handwriting complexity."
        )

    # Save to BytesIO
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)

    return buffer


def apply_run_formatting(run, is_bold: bool, font_size_cat: str):
    """
    Apply formatting to a text run.
    """
    if is_bold:
        run.bold = True
        run.font.color.rgb = RGBColor(180, 0, 0)  # Dark red for emphasized text

    # Set font size based on category
    if font_size_cat == 'large':
        run.font.size = Pt(14)
    elif font_size_cat == 'small':
        run.font.size = Pt(9)
    else:
        run.font.size = Pt(11)

    run.font.name = 'Calibri'


def set_paragraph_alignment(paragraph, alignment: str):
    """
    Set paragraph alignment.
    """
    if alignment == 'center':
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif alignment == 'right':
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    else:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT


def generate_plain_docx(text: str, title: str = "Converted Document") -> io.BytesIO:
    """
    Generate a simple .docx with plain text (fallback mode).
    Splits text into paragraphs by blank lines.
    """
    doc = Document()

    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(11)

    doc.add_heading(title, level=0)

    # Split by double newlines for paragraphs
    paragraphs = text.split('\n\n')

    for para_text in paragraphs:
        lines = para_text.strip().split('\n')
        for line in lines:
            line = line.strip()
            if line:
                # Detect headings by common markers
                if line.startswith('#'):
                    clean = line.lstrip('#').strip()
                    level = min(line.count('#', 0, line.index(' ') if ' ' in line else len(line)), 4)
                    doc.add_heading(clean, level=level)
                else:
                    doc.add_paragraph(line)

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)

    return buffer
