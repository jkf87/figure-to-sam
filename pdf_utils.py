#!/usr/bin/env python3
"""
PDF to Image conversion utilities
"""

import io
from pathlib import Path
from typing import List
import fitz  # PyMuPDF
from PIL import Image
import numpy as np


def pdf_to_images(pdf_path: Path, output_dir: Path = None, dpi: int = 200) -> List[Path]:
    """
    Convert PDF pages to images

    Args:
        pdf_path: Path to PDF file
        output_dir: Directory to save images (if None, uses temp directory)
        dpi: Resolution for conversion (default: 200)

    Returns:
        List of paths to generated images
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    # Create output directory if not specified
    if output_dir is None:
        output_dir = pdf_path.parent / f"{pdf_path.stem}_pages"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Open PDF
    pdf_document = fitz.open(str(pdf_path))
    image_paths = []

    # Convert each page
    for page_num in range(len(pdf_document)):
        page = pdf_document[page_num]

        # Calculate zoom factor for desired DPI
        # PyMuPDF default is 72 DPI
        zoom = dpi / 72
        mat = fitz.Matrix(zoom, zoom)

        # Render page to image
        pix = page.get_pixmap(matrix=mat, alpha=False)

        # Convert to PIL Image
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))

        # Save image
        image_filename = f"{pdf_path.stem}_page_{page_num + 1:04d}.png"
        image_path = output_dir / image_filename
        img.save(image_path, "PNG")
        image_paths.append(image_path)

    pdf_document.close()

    return image_paths


def is_pdf_file(file_path: Path) -> bool:
    """Check if file is a PDF"""
    return file_path.suffix.lower() == '.pdf'


def get_pdf_page_count(pdf_path: Path) -> int:
    """Get number of pages in PDF"""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pdf_document = fitz.open(str(pdf_path))
    page_count = len(pdf_document)
    pdf_document.close()

    return page_count
