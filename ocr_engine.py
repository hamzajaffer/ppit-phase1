"""
OCR Engine Module
Handles text extraction from images using Tesseract OCR.
Returns structured data with text content and positional metadata.
"""

import os
import pytesseract
import numpy as np
from PIL import Image
from typing import List, Dict, Any

# Configure Tesseract path for Windows
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


def extract_text_simple(image: Image.Image) -> str:
    """
    Simple text extraction — returns plain text string.
    """
    custom_config = r'--oem 3 --psm 6'
    text = pytesseract.image_to_string(image, config=custom_config)
    return text.strip()


def extract_text_with_data(image: Image.Image) -> List[Dict[str, Any]]:
    """
    Extract text with positional and confidence data.
    Returns list of word-level data with bounding boxes.
    """
    custom_config = r'--oem 3 --psm 6'
    data = pytesseract.image_to_data(image, config=custom_config, output_type=pytesseract.Output.DICT)

    words = []
    n_boxes = len(data['text'])

    for i in range(n_boxes):
        text = data['text'][i].strip()
        conf = int(data['conf'][i])

        # Skip empty text or very low confidence
        if not text or conf < 20:
            continue

        words.append({
            'text': text,
            'left': data['left'][i],
            'top': data['top'][i],
            'width': data['width'][i],
            'height': data['height'][i],
            'conf': conf,
            'block_num': data['block_num'][i],
            'par_num': data['par_num'][i],
            'line_num': data['line_num'][i],
            'word_num': data['word_num'][i],
        })

    return words


def group_words_into_lines(words: List[Dict[str, Any]], line_threshold: int = 15) -> List[List[Dict[str, Any]]]:
    """
    Group detected words into lines based on vertical position (y-coordinate).
    Words with similar 'top' values are on the same line.
    """
    if not words:
        return []

    # Sort by top position, then left
    sorted_words = sorted(words, key=lambda w: (w['top'], w['left']))

    lines = []
    current_line = [sorted_words[0]]

    for word in sorted_words[1:]:
        # Check if this word is on the same line (similar y position)
        avg_top = sum(w['top'] for w in current_line) / len(current_line)
        if abs(word['top'] - avg_top) <= line_threshold:
            current_line.append(word)
        else:
            # Sort current line by x position and save
            current_line.sort(key=lambda w: w['left'])
            lines.append(current_line)
            current_line = [word]

    # Don't forget the last line
    current_line.sort(key=lambda w: w['left'])
    lines.append(current_line)

    return lines


def lines_to_text_blocks(lines: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Convert grouped lines into text blocks with metadata.
    Detects paragraph breaks based on vertical gaps between lines.
    """
    if not lines:
        return []

    blocks = []
    for line_words in lines:
        line_text = ' '.join(w['text'] for w in line_words)
        avg_top = sum(w['top'] for w in line_words) / len(line_words)
        avg_height = sum(w['height'] for w in line_words) / len(line_words)
        min_left = min(w['left'] for w in line_words)
        avg_conf = sum(w['conf'] for w in line_words) / len(line_words)

        blocks.append({
            'text': line_text,
            'top': avg_top,
            'left': min_left,
            'height': avg_height,
            'confidence': avg_conf,
            'word_count': len(line_words),
            'words': line_words,
        })

    return blocks
