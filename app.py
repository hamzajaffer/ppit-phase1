"""
Image-to-Word Converter — Streamlit App
A web application that extracts text from images using Tesseract OCR,
detects formatting (headings, bold, alignment), and generates formatted .docx files.
"""

import streamlit as st
from PIL import Image
import os
import time

from image_preprocessor import preprocess_image, resize_for_ocr
from ocr_engine import (
    extract_text_simple,
    extract_text_with_data,
    group_words_into_lines,
    lines_to_text_blocks
)
from formatting_detector import detect_formatting
from docx_generator import generate_docx, generate_plain_docx


# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Image to Word Converter",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.2rem;
        letter-spacing: -0.02em;
    }

    .sub-header {
        text-align: center;
        color: #6b7280;
        font-size: 1.1rem;
        font-weight: 400;
        margin-bottom: 2rem;
    }

    .upload-section {
        background: linear-gradient(145deg, #f8f9ff 0%, #f0f2ff 100%);
        border: 2px dashed #667eea;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
    }

    .upload-section:hover {
        border-color: #764ba2;
        background: linear-gradient(145deg, #f0f2ff 0%, #ece6ff 100%);
    }

    .stats-card {
        background: linear-gradient(145deg, #ffffff 0%, #f8f9ff 100%);
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    .stats-number {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .stats-label {
        font-size: 0.85rem;
        color: #6b7280;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .result-box {
        background: #fafbff;
        border: 1px solid #e0e3ff;
        border-radius: 12px;
        padding: 1.5rem;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        line-height: 1.6;
        max-height: 400px;
        overflow-y: auto;
    }

    .processing-step {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 0;
        color: #374151;
    }

    .step-done { color: #059669; }
    .step-active { color: #667eea; font-weight: 600; }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8f9ff 0%, #ece6ff 100%);
    }

    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }

    .stDownloadButton > button {
        background: linear-gradient(135deg, #059669 0%, #047857 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(5, 150, 105, 0.3);
    }

    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    processing_mode = st.selectbox(
        "Processing Mode",
        ["🎨 Formatted (Detect Headings & Bold)", "📄 Plain Text Only"],
        index=0
    )

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("""
    This app converts images of documents to editable Word files.
    
    **Features:**
    - 🔍 OCR text extraction
    - 🎨 Heading detection (red text)
    - 📝 Bold/italic formatting
    - 📐 Alignment preservation
    - 📄 .docx generation
    """)

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#9ca3af; font-size:0.8rem;'>"
        "FAST-NUCES • BSAI<br>Phase 1 MVP</div>",
        unsafe_allow_html=True
    )


# ─── Main Header ─────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">📝 Image to Word Converter</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Upload an image and get a formatted Word document in seconds</p>',
    unsafe_allow_html=True
)

# ─── Upload Section ──────────────────────────────────────────────────────────
uploaded_files = st.file_uploader(
    "Upload your images",
    type=["jpg", "jpeg", "png", "bmp", "tiff"],
    accept_multiple_files=True,
    help="Supported formats: JPG, PNG, BMP, TIFF"
)

if uploaded_files:
    # Show uploaded images in columns
    st.markdown("### 🖼️ Uploaded Images")
    cols = st.columns(min(len(uploaded_files), 3))
    images = []

    for idx, uploaded_file in enumerate(uploaded_files):
        img = Image.open(uploaded_file)
        images.append((uploaded_file.name, img))
        with cols[idx % 3]:
            st.image(img, caption=uploaded_file.name, use_container_width=True)

    st.markdown("---")

    # Process button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        process_btn = st.button(
            "🚀 Convert to Word Document",
            use_container_width=True,
            type="primary"
        )

    if process_btn:
        for file_name, image in images:
            st.markdown(f"### 📄 Processing: `{file_name}`")

            progress_bar = st.progress(0)
            status_text = st.empty()

            try:
                # Step 1: Resize
                status_text.markdown("🔄 **Step 1/5:** Resizing image...")
                progress_bar.progress(10)
                resized = resize_for_ocr(image)
                time.sleep(0.3)

                # Step 2: Preprocess
                status_text.markdown("🔄 **Step 2/5:** Preprocessing image...")
                progress_bar.progress(25)
                processed = preprocess_image(resized)
                time.sleep(0.3)

                use_formatted = "Formatted" in processing_mode

                if use_formatted:
                    # Step 3: OCR with data
                    status_text.markdown("🔄 **Step 3/5:** Extracting text with OCR...")
                    progress_bar.progress(45)
                    words = extract_text_with_data(processed)
                    time.sleep(0.3)

                    # Step 4: Group and format
                    status_text.markdown("🔄 **Step 4/5:** Detecting formatting...")
                    progress_bar.progress(65)
                    lines = group_words_into_lines(words)
                    blocks = lines_to_text_blocks(lines)
                    blocks = detect_formatting(image, blocks, image.size[0])
                    time.sleep(0.3)

                    # Step 5: Generate docx
                    status_text.markdown("🔄 **Step 5/5:** Generating Word document...")
                    progress_bar.progress(85)
                    doc_title = os.path.splitext(file_name)[0]
                    docx_buffer = generate_docx(blocks, title=doc_title)

                    # Stats
                    total_words = sum(b['word_count'] for b in blocks)
                    headings_count = sum(1 for b in blocks if b.get('is_heading'))
                    paragraphs_count = sum(1 for b in blocks if b.get('new_paragraph'))
                    extracted_text = '\n'.join(b['text'] for b in blocks)

                else:
                    # Plain text mode
                    status_text.markdown("🔄 **Step 3/5:** Extracting text...")
                    progress_bar.progress(50)
                    extracted_text = extract_text_simple(processed)
                    time.sleep(0.3)

                    status_text.markdown("🔄 **Step 4/5:** Generating document...")
                    progress_bar.progress(75)
                    doc_title = os.path.splitext(file_name)[0]
                    docx_buffer = generate_plain_docx(extracted_text, title=doc_title)

                    total_words = len(extracted_text.split())
                    headings_count = 0
                    paragraphs_count = extracted_text.count('\n\n') + 1

                progress_bar.progress(100)
                status_text.markdown("✅ **Done!** Document generated successfully.")

                # ─── Results ──────────────────────────────────────────
                st.markdown("#### 📊 Extraction Results")

                # Stats cards
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.markdown(
                        f'<div class="stats-card">'
                        f'<div class="stats-number">{total_words}</div>'
                        f'<div class="stats-label">Words Found</div></div>',
                        unsafe_allow_html=True
                    )
                with c2:
                    st.markdown(
                        f'<div class="stats-card">'
                        f'<div class="stats-number">{headings_count}</div>'
                        f'<div class="stats-label">Headings</div></div>',
                        unsafe_allow_html=True
                    )
                with c3:
                    st.markdown(
                        f'<div class="stats-card">'
                        f'<div class="stats-number">{paragraphs_count}</div>'
                        f'<div class="stats-label">Paragraphs</div></div>',
                        unsafe_allow_html=True
                    )
                with c4:
                    avg_conf = 0
                    if use_formatted and blocks:
                        avg_conf = sum(b['confidence'] for b in blocks) / len(blocks)
                    st.markdown(
                        f'<div class="stats-card">'
                        f'<div class="stats-number">{avg_conf:.0f}%</div>'
                        f'<div class="stats-label">Confidence</div></div>',
                        unsafe_allow_html=True
                    )

                # Show extracted text
                with st.expander("📝 Extracted Text Preview", expanded=True):
                    st.markdown(
                        f'<div class="result-box">{extracted_text}</div>',
                        unsafe_allow_html=True
                    )

                # Download button
                docx_filename = f"{os.path.splitext(file_name)[0]}_converted.docx"
                st.download_button(
                    label=f"📥 Download {docx_filename}",
                    data=docx_buffer,
                    file_name=docx_filename,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True
                )

                st.markdown("---")

            except Exception as e:
                progress_bar.progress(100)
                status_text.markdown(f"❌ **Error:** {str(e)}")
                st.error(f"Failed to process {file_name}: {str(e)}")

                # Fallback: try plain text extraction
                st.warning("Attempting fallback plain-text extraction...")
                try:
                    text = extract_text_simple(processed if 'processed' in dir() else Image.open(uploaded_file))
                    if text:
                        docx_buffer = generate_plain_docx(text)
                        st.download_button(
                            label=f"📥 Download (Plain Text)",
                            data=docx_buffer,
                            file_name=f"{os.path.splitext(file_name)[0]}_plain.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                        )
                except Exception as fallback_e:
                    st.error(f"Fallback also failed: {str(fallback_e)}")

else:
    # Empty state
    st.markdown("""
    <div class="upload-section">
        <p style="font-size: 3rem; margin-bottom: 0.5rem;">📸</p>
        <p style="font-size: 1.2rem; font-weight: 600; color: #374151;">
            Drop your images here or click to browse
        </p>
        <p style="color: #9ca3af; font-size: 0.9rem;">
            Supports JPG, PNG, BMP, TIFF • Max file size: 200MB
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feature showcase
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### ✨ Features")

    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown("""
        <div class="stats-card">
            <p style="font-size: 2rem;">🔍</p>
            <p style="font-weight: 600;">Smart OCR</p>
            <p style="color: #6b7280; font-size: 0.85rem;">
                Powered by Tesseract OCR engine with image preprocessing
            </p>
        </div>
        """, unsafe_allow_html=True)
    with f2:
        st.markdown("""
        <div class="stats-card">
            <p style="font-size: 2rem;">🎨</p>
            <p style="font-weight: 600;">Format Detection</p>
            <p style="color: #6b7280; font-size: 0.85rem;">
                Detects headings, bold text, alignment, and paragraph structure
            </p>
        </div>
        """, unsafe_allow_html=True)
    with f3:
        st.markdown("""
        <div class="stats-card">
            <p style="font-size: 2rem;">📄</p>
            <p style="font-weight: 600;">Word Export</p>
            <p style="color: #6b7280; font-size: 0.85rem;">
                Generates clean, formatted .docx files ready to edit
            </p>
        </div>
        """, unsafe_allow_html=True)
