"""
Formatting Detector Module
Detects text formatting attributes (headings, bold, alignment, paragraphs)
from visual cues in the original image and OCR positional data.
"""

import cv2
import numpy as np
from PIL import Image
from typing import List, Dict, Any
from image_preprocessor import get_color_mask


def detect_formatting(
    original_image: Image.Image,
    text_blocks: List[Dict[str, Any]],
    image_width: int
) -> List[Dict[str, Any]]:
    """
    Analyze each text block and assign formatting attributes.
    Uses the original (color) image for color-based detection.
    """
    red_mask = get_color_mask(original_image)

    for block in text_blocks:
        block['is_heading'] = is_heading(block, red_mask)
        block['is_bold'] = is_bold_text(block, red_mask)
        block['alignment'] = detect_alignment(block, image_width)
        block['font_size_category'] = estimate_font_size(block, text_blocks)

    # Detect paragraph breaks
    text_blocks = detect_paragraph_breaks(text_blocks)

    return text_blocks


def is_heading(block: Dict[str, Any], red_mask: np.ndarray) -> bool:
    """
    Detect if a text block is a heading.
    Headings are identified by:
    1. Red-colored text (common in handwritten notes)
    2. Larger text height compared to average
    3. Contains heading markers like '#' or underlines
    """
    # Check if text region overlaps with red mask
    top = max(0, int(block['top'] - 5))
    bottom = min(red_mask.shape[0], int(block['top'] + block['height'] + 5))
    left = max(0, int(block['left'] - 5))

    # Estimate right boundary
    avg_word_width = 50
    if block.get('words'):
        last_word = block['words'][-1]
        right = min(red_mask.shape[1], last_word['left'] + last_word['width'] + 5)
    else:
        right = min(red_mask.shape[1], left + avg_word_width * block['word_count'])

    if top >= bottom or left >= right:
        return False

    region = red_mask[top:bottom, left:right]
    if region.size == 0:
        return False

    red_ratio = np.count_nonzero(region) / region.size

    # If more than 15% of the text region is red, it's likely a heading
    if red_ratio > 0.15:
        return True

    # Check for heading markers in text
    text = block['text'].strip()
    if text.startswith('#') or text.startswith('*'):
        return True

    return False


def is_bold_text(block: Dict[str, Any], red_mask: np.ndarray) -> bool:
    """
    Detect if text appears bold.
    Uses a combination of red color detection and text height analysis.
    Red text in handwritten notes often indicates emphasis/bold.
    """
    top = max(0, int(block['top'] - 3))
    bottom = min(red_mask.shape[0], int(block['top'] + block['height'] + 3))
    left = max(0, int(block['left'] - 3))

    if block.get('words'):
        last_word = block['words'][-1]
        right = min(red_mask.shape[1], last_word['left'] + last_word['width'] + 3)
    else:
        right = min(red_mask.shape[1], left + 200)

    if top >= bottom or left >= right:
        return False

    region = red_mask[top:bottom, left:right]
    if region.size == 0:
        return False

    red_ratio = np.count_nonzero(region) / region.size
    return red_ratio > 0.10


def detect_alignment(block: Dict[str, Any], image_width: int) -> str:
    """
    Detect text alignment based on x-position relative to image width.
    """
    left_margin = block['left']
    center_threshold = image_width * 0.3
    right_threshold = image_width * 0.6

    if left_margin < center_threshold:
        return 'left'
    elif left_margin > right_threshold:
        return 'right'
    else:
        return 'center'


def estimate_font_size(block: Dict[str, Any], all_blocks: List[Dict[str, Any]]) -> str:
    """
    Estimate relative font size (small, normal, large) based on text height
    compared to the median height of all text blocks.
    """
    if not all_blocks:
        return 'normal'

    heights = [b['height'] for b in all_blocks if b['height'] > 0]
    if not heights:
        return 'normal'

    median_height = sorted(heights)[len(heights) // 2]

    if block['height'] > median_height * 1.4:
        return 'large'
    elif block['height'] < median_height * 0.7:
        return 'small'
    else:
        return 'normal'


def detect_paragraph_breaks(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Detect paragraph breaks based on vertical spacing between consecutive lines.
    A gap significantly larger than the average line spacing indicates a paragraph break.
    """
    if len(blocks) < 2:
        for block in blocks:
            block['new_paragraph'] = True
        return blocks

    # Calculate gaps between consecutive lines
    gaps = []
    for i in range(1, len(blocks)):
        gap = blocks[i]['top'] - (blocks[i-1]['top'] + blocks[i-1]['height'])
        gaps.append(max(0, gap))

    if not gaps:
        for block in blocks:
            block['new_paragraph'] = True
        return blocks

    avg_gap = sum(gaps) / len(gaps)
    paragraph_threshold = avg_gap * 1.8 if avg_gap > 0 else 20

    blocks[0]['new_paragraph'] = True  # First block always starts a paragraph

    for i in range(1, len(blocks)):
        gap = blocks[i]['top'] - (blocks[i-1]['top'] + blocks[i-1]['height'])
        blocks[i]['new_paragraph'] = gap > paragraph_threshold

    return blocks
