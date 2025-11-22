#!/usr/bin/env python3
"""
SAM Object Detector - Automatic object detection and extraction using SAM2.1
Optimized for M4 Mac with 32GB RAM

This script automatically detects all objects in images using the Segment Anything Model (SAM),
extracts each object, and saves them as transparent PNG files.
"""

import sys
import gc
from pathlib import Path
from typing import List, Tuple, Optional
import time

import torch
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from ultralytics import SAM

import config


class SAMObjectDetector:
    """Automatic object detection and extraction using SAM2.1"""

    def __init__(self, model_name: str = None, device: str = None):
        """
        Initialize SAM object detector

        Args:
            model_name: SAM model to use (default from config)
            device: Device to run on ('mps', 'cpu', 'cuda', or 'auto')
        """
        self.model_name = model_name or config.SAM_MODEL
        self.device = self._setup_device(device or config.DEVICE)
        self.model = None

        print(f"Initializing SAM Object Detector")
        print(f"  Model: {self.model_name}")
        print(f"  Device: {self.device}")
        print(f"  Output format: {config.OUTPUT_FORMAT}")

    def _setup_device(self, device: str) -> str:
        """
        Setup and validate compute device

        Args:
            device: Device preference ('mps', 'cpu', 'cuda', or 'auto')

        Returns:
            Valid device string
        """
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
        else:
            if device == "mps" and not torch.backends.mps.is_available():
                print(f"  ⚠ MPS not available, falling back to CPU")
                device = "cpu"
            elif device == "cuda" and not torch.cuda.is_available():
                print(f"  ⚠ CUDA not available, falling back to CPU")
                device = "cpu"

        return device

    def load_model(self):
        """Load SAM model"""
        if self.model is not None:
            print("  Model already loaded, skipping...")
            return

        print(f"\nLoading SAM model: {self.model_name}")
        print("  (This may take a few moments on first run while downloading...)")

        try:
            # Load SAM model - Ultralytics will auto-download if not cached
            self.model = SAM(self.model_name)
            print(f"  ✓ Model loaded successfully")

        except Exception as e:
            print(f"  ✗ Error loading model: {e}")
            sys.exit(1)

    def detect_objects(self, image_path: Path) -> Optional[List[dict]]:
        """
        Detect all objects in an image

        Args:
            image_path: Path to input image

        Returns:
            List of detected object masks with metadata, or None if error
        """
        if self.model is None:
            self.load_model()

        try:
            # Run SAM inference
            # Setting verbose=False to reduce console output
            results = self.model(
                str(image_path),
                device=self.device,
                retina_masks=True,  # High-quality masks
                imgsz=1024,  # Input image size
                conf=config.CONFIDENCE_THRESHOLD,
                iou=config.IOU_THRESHOLD,
                verbose=False
            )

            # Extract masks from results
            if len(results) == 0 or results[0].masks is None:
                print(f"    No objects detected in {image_path.name}")
                return None

            result = results[0]
            masks = result.masks.data.cpu().numpy()  # Shape: (N, H, W)
            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else None

            # Convert to list of dictionaries
            detected_objects = []
            for i in range(len(masks)):
                mask = masks[i]
                area = np.sum(mask)

                # Filter by minimum area
                if area < config.MIN_OBJECT_AREA:
                    continue

                obj_data = {
                    'mask': mask,
                    'area': int(area),
                    'bbox': boxes[i] if boxes is not None else None,
                }

                detected_objects.append(obj_data)

            return detected_objects

        except Exception as e:
            print(f"    ✗ Error detecting objects: {e}")
            return None

    def extract_object_rgba(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        bbox: Optional[np.ndarray] = None
    ) -> Image.Image:
        """
        Extract object as RGBA image with transparent background

        Args:
            image: Original image (H, W, 3) in RGB
            mask: Binary mask (H, W) with values 0 or 1
            bbox: Bounding box [x1, y1, x2, y2] for cropping (optional)

        Returns:
            PIL Image in RGBA format
        """
        # Ensure mask is binary (0 or 1)
        mask_binary = (mask > 0.5).astype(np.uint8)

        # Create alpha channel (0-255)
        alpha = (mask_binary * 255).astype(np.uint8)

        # Combine RGB image with alpha channel
        rgba = np.dstack((image, alpha))

        # Crop to bounding box if requested
        if config.CROP_TO_BBOX and bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)

            # Add padding
            padding = config.CROP_PADDING
            h, w = image.shape[:2]
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)

            rgba = rgba[y1:y2, x1:x2]

        # Convert to PIL Image
        return Image.fromarray(rgba, 'RGBA')

    def extract_object_rgb(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        bbox: Optional[np.ndarray] = None
    ) -> Image.Image:
        """
        Extract object as RGB image with black background

        Args:
            image: Original image (H, W, 3) in RGB
            mask: Binary mask (H, W) with values 0 or 1
            bbox: Bounding box [x1, y1, x2, y2] for cropping (optional)

        Returns:
            PIL Image in RGB format
        """
        # Ensure mask is binary (0 or 1)
        mask_binary = (mask > 0.5).astype(np.uint8)

        # Create 3-channel mask
        mask_3ch = np.repeat(mask_binary[:, :, np.newaxis], 3, axis=2)

        # Apply mask to image
        masked_image = image * mask_3ch

        # Crop to bounding box if requested
        if config.CROP_TO_BBOX and bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)

            # Add padding
            padding = config.CROP_PADDING
            h, w = image.shape[:2]
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)

            masked_image = masked_image[y1:y2, x1:x2]

        # Convert to PIL Image
        return Image.fromarray(masked_image, 'RGB')

    def save_visualization(
        self,
        image_path: Path,
        image: np.ndarray,
        masks: List[np.ndarray],
        output_dir: Path
    ):
        """
        Save visualization with all detected objects outlined

        Args:
            image_path: Original image path
            image: Original image (H, W, 3) in RGB
            masks: List of binary masks
            output_dir: Output directory
        """
        import matplotlib
        matplotlib.use('Agg')  # Use non-GUI backend for thread safety
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        fig, ax = plt.subplots(1, 1, figsize=(12, 12))
        ax.imshow(image)

        # Generate random colors for each mask
        for mask in masks:
            color = np.random.random(3)

            # Show mask overlay
            colored_mask = np.zeros((*mask.shape, 4))
            colored_mask[mask > 0.5] = [*color, 0.4]  # Semi-transparent
            ax.imshow(colored_mask)

        ax.axis('off')
        ax.set_title(f"Detected Objects: {len(masks)}", fontsize=16)

        # Save
        vis_filename = config.VISUALIZATION_FILENAME_PATTERN.format(
            image_name=image_path.stem
        )
        output_path = output_dir / vis_filename
        plt.savefig(output_path, bbox_inches='tight', dpi=150)
        plt.close(fig)  # Close the specific figure
        plt.close('all')  # Close all figures to free memory

        if config.VERBOSE:
            print(f"    Saved visualization: {output_path.name}")

    def process_image(self, image_path: Path, output_base_dir: Path) -> Tuple[int, float]:
        """
        Process a single image - detect and extract all objects

        Args:
            image_path: Path to input image
            output_base_dir: Base output directory

        Returns:
            Tuple of (number of objects extracted, processing time in seconds)
        """
        start_time = time.time()

        if config.VERBOSE:
            print(f"\nProcessing: {image_path.name}")

        # Create output directory for this image
        output_dir = output_base_dir / image_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load image
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"  ✗ Error loading image: {image_path}")
            return 0, 0

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Detect objects
        detected_objects = self.detect_objects(image_path)

        if not detected_objects:
            print(f"  ⚠ No objects detected")
            return 0, time.time() - start_time

        num_objects = len(detected_objects)
        if config.VERBOSE:
            print(f"    Found {num_objects} objects")

        # Sort by area (largest first)
        detected_objects.sort(key=lambda x: x['area'], reverse=True)

        # Extract and save each object
        for idx, obj_data in enumerate(detected_objects):
            mask = obj_data['mask']
            bbox = obj_data['bbox']
            area = obj_data['area']

            # Generate filename
            obj_filename = config.OBJECT_FILENAME_PATTERN.format(
                image_name=image_path.stem,
                idx=idx
            )

            # Save in requested format(s)
            if config.OUTPUT_FORMAT in ["rgba", "both"]:
                rgba_image = self.extract_object_rgba(image_rgb, mask, bbox)
                rgba_path = output_dir / obj_filename
                rgba_image.save(
                    rgba_path,
                    'PNG',
                    compress_level=config.PNG_COMPRESSION
                )

            if config.OUTPUT_FORMAT in ["rgb", "both"]:
                rgb_image = self.extract_object_rgb(image_rgb, mask, bbox)
                rgb_filename = obj_filename.replace('.png', '_rgb.png')
                rgb_path = output_dir / rgb_filename
                rgb_image.save(
                    rgb_path,
                    'PNG',
                    compress_level=config.PNG_COMPRESSION
                )

            # Save binary mask if requested
            if config.SAVE_BINARY_MASKS:
                mask_uint8 = ((mask > 0.5) * 255).astype(np.uint8)
                mask_image = Image.fromarray(mask_uint8, 'L')
                mask_filename = obj_filename.replace('.png', '_mask.png')
                mask_path = output_dir / mask_filename
                mask_image.save(mask_path)

        # Save visualization if requested
        if config.SAVE_VISUALIZATION:
            masks_list = [obj['mask'] for obj in detected_objects]
            self.save_visualization(image_path, image_rgb, masks_list, output_dir)

        elapsed_time = time.time() - start_time

        if config.VERBOSE:
            print(f"    ✓ Extracted {num_objects} objects in {elapsed_time:.1f}s")
            print(f"    Saved to: {output_dir}/")

        return num_objects, elapsed_time

    def process_directory(self, input_dir: Path, output_dir: Path) -> dict:
        """
        Process all images in a directory

        Args:
            input_dir: Input directory containing images
            output_dir: Output directory for results

        Returns:
            Dictionary with processing statistics
        """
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
            'total_objects': 0,
            'total_time': 0,
            'successful': 0,
            'failed': 0
        }

        for image_path in tqdm(image_files, desc="Processing images"):
            try:
                num_objects, elapsed_time = self.process_image(image_path, output_dir)

                stats['total_objects'] += num_objects
                stats['total_time'] += elapsed_time
                stats['successful'] += 1

                # Memory cleanup for M4 Mac
                if config.AUTO_CLEANUP:
                    gc.collect()
                    if self.device == "mps":
                        torch.mps.empty_cache()

            except Exception as e:
                print(f"\n✗ Error processing {image_path.name}: {e}")
                stats['failed'] += 1
                continue

        return stats

    def print_summary(self, stats: dict):
        """Print processing summary"""
        print("\n" + "=" * 60)
        print("PROCESSING SUMMARY")
        print("=" * 60)
        print(f"Total images processed: {stats['successful']}/{stats['total_images']}")
        print(f"Total objects extracted: {stats['total_objects']}")
        print(f"Total processing time: {stats['total_time']:.1f}s")

        if stats['successful'] > 0:
            avg_time = stats['total_time'] / stats['successful']
            avg_objects = stats['total_objects'] / stats['successful']
            print(f"Average time per image: {avg_time:.1f}s")
            print(f"Average objects per image: {avg_objects:.1f}")

        if stats['failed'] > 0:
            print(f"\n⚠ Failed: {stats['failed']} images")

        print("=" * 60)


def main():
    """Main entry point"""
    print("=" * 60)
    print("SAM Object Detector - Automatic Object Extraction")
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
    detector = SAMObjectDetector()

    # Load model
    detector.load_model()

    # Process images
    stats = detector.process_directory(config.INPUT_DIR, config.OUTPUT_DIR)

    if stats:
        detector.print_summary(stats)

    print("\n✓ Done!")


if __name__ == "__main__":
    main()
