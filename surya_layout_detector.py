#!/usr/bin/env python3
"""
Surya Layout Detector - Document layout analysis for text, tables, and figures
Optimized for M4 Mac with 32GB RAM
"""

import sys
import gc
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import time

import torch
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# Surya for layout detection
from surya.foundation import FoundationPredictor
from surya.layout import LayoutPredictor
from surya.settings import settings

import config


class SuryaLayoutDetector:
    """Document layout analysis using Surya OCR for text, tables, and figures separation"""

    def __init__(self, device: str = None):
        """
        Initialize Surya Layout Detector

        Args:
            device: Device to run on ('mps', 'cpu', 'cuda', or 'auto')
        """
        self.device = self._setup_device(device or config.DEVICE)
        self.foundation_predictor = None
        self.layout_predictor = None

        print(f"Initializing Surya Layout Detector")
        print(f"  Device: {self.device}")
        print(f"  Output format: {config.OUTPUT_FORMAT}")

    def _setup_device(self, device: str) -> str:
        """Setup and validate compute device"""
        if device == "auto":
            if torch.backends.mps.is_available():
                device = "mps"
                print("  ✓ MPS (Metal Performance Shaders) available - using Apple Silicon GPU")
            elif torch.cuda.is_available():
                device = "cuda"
                print("  ✓ CUDA available - using NVIDIA GPU")
            else:
                device = "cpu"
                print("  ⚠ No GPU acceleration available - using CPU")
        return device

    def load_model(self):
        """Load Surya layout detection models"""
        if self.layout_predictor is not None:
            print("  Model already loaded, skipping...")
            return

        print(f"\nLoading Surya Layout Detection models")
        print("  (This may take a few moments on first run...)")

        try:
            # Load foundation predictor
            self.foundation_predictor = FoundationPredictor()

            # Load layout predictor
            self.layout_predictor = LayoutPredictor(self.foundation_predictor)

            print(f"  ✓ Models loaded successfully on {self.device}")

        except Exception as e:
            print(f"  ✗ Error loading model: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    def detect_layout(self, image_path: Path) -> Optional[List[Dict]]:
        """
        Detect document layout elements (text, tables, figures)

        Args:
            image_path: Path to input image

        Returns:
            List of detected layout elements with type, bbox, and confidence
        """
        if self.layout_predictor is None:
            self.load_model()

        try:
            # Load image
            image = Image.open(image_path).convert("RGB")
            image_np = np.array(image)
            h, w = image_np.shape[:2]

            # Perform layout detection
            layout_results = self.layout_predictor([image])

            if not layout_results or len(layout_results) == 0:
                print(f"    No layout elements detected in {image_path.name}")
                return None

            # Extract layout elements
            detected_elements = []
            for page_layout in layout_results:
                for element in page_layout.bboxes:
                    # element has: polygon, label, confidence, position, top_k
                    polygon = np.array(element.polygon)
                    label = element.label
                    confidence = element.confidence

                    # Convert polygon to bbox [x1, y1, x2, y2]
                    # Polygon is a list of [x1, y1, x2, y2, x3, y3, x4, y4]
                    polygon_arr = np.array(polygon)
                    x_coords = polygon_arr[::2]  # x coordinates
                    y_coords = polygon_arr[1::2]  # y coordinates
                    x1 = int(np.min(x_coords))
                    x2 = int(np.max(x_coords))
                    y1 = int(np.min(y_coords))
                    y2 = int(np.max(y_coords))
                    bbox_array = np.array([x1, y1, x2, y2])

                    # Create binary mask from polygon
                    mask = np.zeros((h, w), dtype=np.uint8)
                    polygon_points = polygon_arr.reshape(-1, 2).astype(np.int32)
                    cv2.fillPoly(mask, [polygon_points], 1)

                    # Calculate area
                    area = int(np.sum(mask))

                    # Filter by minimum area
                    if area < config.MIN_OBJECT_AREA:
                        continue

                    detected_elements.append({
                        'mask': mask,
                        'bbox': bbox_array,
                        'area': area,
                        'score': float(confidence),
                        'type': label  # e.g., 'Text', 'Table', 'Figure', 'Title', etc.
                    })

            if len(detected_elements) == 0:
                print(f"    No valid layout elements detected in {image_path.name}")
                return None

            # Sort by area (largest first)
            detected_elements.sort(key=lambda x: x['area'], reverse=True)

            if config.VERBOSE:
                type_counts = {}
                for elem in detected_elements:
                    elem_type = elem['type']
                    type_counts[elem_type] = type_counts.get(elem_type, 0) + 1
                print(f"    Detected: {', '.join([f'{count} {typ}' for typ, count in type_counts.items()])}")

            return detected_elements

        except Exception as e:
            print(f"    ✗ Error detecting layout: {e}")
            import traceback
            traceback.print_exc()
            return None

    def extract_element_rgba(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        bbox: Optional[np.ndarray] = None
    ) -> Image.Image:
        """Extract element as RGBA image with transparent background"""
        mask_binary = (mask > 0.5).astype(np.uint8)
        alpha = (mask_binary * 255).astype(np.uint8)
        rgba = np.dstack((image, alpha))

        if config.CROP_TO_BBOX and bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            padding = config.CROP_PADDING
            h, w = image.shape[:2]
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)
            rgba = rgba[y1:y2, x1:x2]

        return Image.fromarray(rgba, 'RGBA')

    def extract_element_rgb(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        bbox: Optional[np.ndarray] = None
    ) -> Image.Image:
        """Extract element as RGB image with black background"""
        mask_binary = (mask > 0.5).astype(np.uint8)
        mask_3ch = np.repeat(mask_binary[:, :, np.newaxis], 3, axis=2)
        masked_image = image * mask_3ch

        if config.CROP_TO_BBOX and bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            padding = config.CROP_PADDING
            h, w = image.shape[:2]
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)
            masked_image = masked_image[y1:y2, x1:x2]

        return Image.fromarray(masked_image, 'RGB')

    def save_visualization(
        self,
        image_path: Path,
        image: np.ndarray,
        elements: List[Dict],
        output_dir: Path
    ):
        """Save visualization with detected layout elements"""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        fig, ax = plt.subplots(1, 1, figsize=(12, 12))
        ax.imshow(image)

        # Color map for different element types
        color_map = {
            'Text': 'blue',
            'Title': 'purple',
            'Table': 'green',
            'Figure': 'red',
            'List': 'orange',
            'Caption': 'cyan',
            'Formula': 'magenta',
            'unknown': 'gray'
        }

        for elem in elements:
            bbox = elem['bbox']
            elem_type = elem.get('type', 'unknown')
            color = color_map.get(elem_type, 'yellow')

            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1

            rect = patches.Rectangle(
                (x1, y1), width, height,
                linewidth=2, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)

            # Add label
            ax.text(
                x1, y1 - 5,
                f"{elem_type}",
                color=color,
                fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7)
            )

        ax.axis('off')
        ax.set_title(f"Layout Detection: {len(elements)} elements", fontsize=16)

        # Save
        vis_filename = config.VISUALIZATION_FILENAME_PATTERN.format(
            image_name=image_path.stem
        )
        output_path = output_dir / vis_filename
        plt.savefig(output_path, bbox_inches='tight', dpi=150)
        plt.close(fig)
        plt.close('all')

        if config.VERBOSE:
            print(f"    Saved visualization: {output_path.name}")

    def process_image(self, image_path: Path, output_base_dir: Path) -> Tuple[int, float]:
        """Process a single image - detect and extract layout elements"""
        start_time = time.time()

        if config.VERBOSE:
            print(f"\nProcessing: {image_path.name}")

        # Create output directory
        output_dir = output_base_dir / image_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load image
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"  ✗ Error loading image: {image_path}")
            return 0, 0

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Detect layout elements
        detected_elements = self.detect_layout(image_path)

        if not detected_elements:
            print(f"  ⚠ No layout elements detected")
            return 0, time.time() - start_time

        num_elements = len(detected_elements)
        if config.VERBOSE:
            print(f"    Found {num_elements} layout elements")

        # Extract and save each element
        for idx, elem_data in enumerate(detected_elements):
            mask = elem_data['mask']
            bbox = elem_data['bbox']
            elem_type = elem_data.get('type', 'unknown')

            # Generate filename with type
            obj_filename = f"{image_path.stem}_{elem_type}_{idx:04d}.png"

            # Save in requested format(s)
            if config.OUTPUT_FORMAT in ["rgba", "both"]:
                rgba_image = self.extract_element_rgba(image_rgb, mask, bbox)
                rgba_path = output_dir / obj_filename
                rgba_image.save(rgba_path, 'PNG', compress_level=config.PNG_COMPRESSION)

            if config.OUTPUT_FORMAT in ["rgb", "both"]:
                rgb_image = self.extract_element_rgb(image_rgb, mask, bbox)
                rgb_filename = obj_filename.replace('.png', '_rgb.png')
                rgb_path = output_dir / rgb_filename
                rgb_image.save(rgb_path, 'PNG', compress_level=config.PNG_COMPRESSION)

            # Save binary mask if requested
            if config.SAVE_BINARY_MASKS:
                mask_uint8 = ((mask > 0.5) * 255).astype(np.uint8)
                mask_image = Image.fromarray(mask_uint8, 'L')
                mask_filename = obj_filename.replace('.png', '_mask.png')
                mask_path = output_dir / mask_filename
                mask_image.save(mask_path)

        # Save visualization if requested
        if config.SAVE_VISUALIZATION:
            self.save_visualization(image_path, image_rgb, detected_elements, output_dir)

        elapsed_time = time.time() - start_time

        if config.VERBOSE:
            print(f"    ✓ Extracted {num_elements} elements in {elapsed_time:.1f}s")
            print(f"    Saved to: {output_dir}/")

        return num_elements, elapsed_time

    def process_directory(self, input_dir: Path, output_dir: Path) -> dict:
        """Process all images in a directory"""
        # Find all image files
        image_files = []
        for ext in config.SUPPORTED_EXTENSIONS:
            image_files.extend(input_dir.glob(f"*{ext}"))
            image_files.extend(input_dir.glob(f"*{ext.upper()}"))

        if not image_files:
            print(f"No images found in {input_dir}")
            print(f"Supported formats: {', '.join(config.SUPPORTED_EXTENSIONS)}")
            return {}

        print(f"\nFound {len(image_files)} images to process")
        print(f"Output directory: {output_dir}")

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Process each image
        stats = {
            'total_images': len(image_files),
            'total_elements': 0,
            'total_time': 0,
            'successful': 0,
            'failed': 0
        }

        for image_path in tqdm(image_files, desc="Processing images"):
            try:
                num_elements, elapsed_time = self.process_image(image_path, output_dir)

                stats['total_elements'] += num_elements
                stats['total_time'] += elapsed_time
                stats['successful'] += 1

                # Memory cleanup
                if config.AUTO_CLEANUP:
                    gc.collect()
                    if self.device == "mps":
                        torch.mps.empty_cache()
                    elif self.device == "cuda":
                        torch.cuda.empty_cache()

            except Exception as e:
                print(f"\n✗ Error processing {image_path.name}: {e}")
                import traceback
                traceback.print_exc()
                stats['failed'] += 1
                continue

        return stats

    def print_summary(self, stats: dict):
        """Print processing summary"""
        print("\n" + "=" * 60)
        print("LAYOUT DETECTION SUMMARY")
        print("=" * 60)
        print(f"Total images processed: {stats['successful']}/{stats['total_images']}")
        print(f"Total elements extracted: {stats['total_elements']}")
        print(f"Total processing time: {stats['total_time']:.1f}s")

        if stats['successful'] > 0:
            avg_time = stats['total_time'] / stats['successful']
            avg_elements = stats['total_elements'] / stats['successful']
            print(f"Average time per image: {avg_time:.1f}s")
            print(f"Average elements per image: {avg_elements:.1f}")

        if stats['failed'] > 0:
            print(f"\n⚠ Failed: {stats['failed']} images")

        print("=" * 60)


def main():
    """Main entry point"""
    print("=" * 60)
    print("Surya Layout Detector - Document Layout Analysis")
    print("Separates Text, Tables, Figures, and more")
    print("Optimized for M4 Mac with 32GB RAM")
    print("=" * 60)

    # Validate configuration
    errors = config.validate_config()
    if errors:
        print("\n✗ Configuration errors:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)

    # Initialize detector
    detector = SuryaLayoutDetector()

    # Load model
    detector.load_model()

    # Process images
    stats = detector.process_directory(config.INPUT_DIR, config.OUTPUT_DIR)

    if stats:
        detector.print_summary(stats)

    print("\n✓ Done!")


if __name__ == "__main__":
    main()
