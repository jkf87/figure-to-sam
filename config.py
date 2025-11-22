"""
Configuration settings for SAM object detection
Optimized for M4 Mac with 32GB RAM
"""
import os
from pathlib import Path

# ==================== PATHS ====================
# Input directory containing images to process
INPUT_DIR = Path("input")

# Output directory for extracted objects
OUTPUT_DIR = Path("output")

# Model cache directory (where SAM models will be downloaded)
MODEL_CACHE_DIR = Path.home() / ".cache" / "ultralytics"

# ==================== MODEL SETTINGS ====================
# Model backend to use
# Options: "sam3" (HuggingFace Transformers - gated, requires auth), "sam2.1" (Ultralytics - recommended)
MODEL_BACKEND = "sam2.1"

# SAM3 model variant (for HuggingFace Transformers backend)
# Options: "facebook/sam3"
SAM3_MODEL = "facebook/sam3"

# SAM2.1 model variant (for Ultralytics backend - legacy)
# Options: "sam2.1_t.pt" (tiny), "sam2.1_s.pt" (small), "sam2.1_b.pt" (base), "sam2.1_l.pt" (large)
SAM2_MODEL = "sam2.1_b.pt"

# Device to use for inference
# Options: "mps" (Apple Silicon GPU), "cpu", "cuda" (NVIDIA GPU)
# Set to "auto" to automatically detect best available device
DEVICE = "auto"

# ==================== SEGMENTATION PARAMETERS ====================
# Minimum area (in pixels) for detected objects
# Objects smaller than this will be filtered out
# Increase this value to ignore tiny objects/noise
MIN_OBJECT_AREA = 100

# Confidence threshold for object detection (0.0 to 1.0)
# Higher values = more conservative detection (fewer but higher quality masks)
# Lower values = more aggressive detection (more masks but may include noise)
CONFIDENCE_THRESHOLD = 0.25

# IoU (Intersection over Union) threshold for NMS (Non-Maximum Suppression)
# Used to filter overlapping detections
# Higher values = allow more overlap
IOU_THRESHOLD = 0.7

# ==================== OUTPUT SETTINGS ====================
# Output format for extracted objects
# "rgba" = transparent PNG with alpha channel (recommended)
# "rgb" = regular PNG with black background
# "both" = save both formats
OUTPUT_FORMAT = "rgba"

# Whether to save the binary masks (black and white)
SAVE_BINARY_MASKS = False

# Whether to save visualization of all detected objects on original image
SAVE_VISUALIZATION = True

# Image quality for PNG compression (0-9, where 9 is highest quality/largest file)
PNG_COMPRESSION = 6

# ==================== PROCESSING SETTINGS ====================
# Batch size for processing multiple images
# Set to 1 for memory-constrained systems
BATCH_SIZE = 1

# Whether to crop extracted objects to their bounding box
# True = smaller file sizes, False = preserve original image dimensions
CROP_TO_BBOX = True

# Add padding around cropped objects (in pixels)
# Only used if CROP_TO_BBOX is True
CROP_PADDING = 10

# ==================== PERFORMANCE SETTINGS ====================
# Enable automatic garbage collection after each image
# Helps manage memory on M4 Mac
AUTO_CLEANUP = True

# Print detailed progress information
VERBOSE = True

# ==================== FILE NAMING ====================
# How to name extracted object files
# "{image_name}_{idx:04d}.png" = original_name_0001.png, original_name_0002.png, etc.
OBJECT_FILENAME_PATTERN = "{image_name}_object_{idx:04d}.png"

# How to name visualization files
VISUALIZATION_FILENAME_PATTERN = "{image_name}_visualization.png"

# ==================== SUPPORTED IMAGE FORMATS ====================
SUPPORTED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"]

# ==================== ENVIRONMENT VARIABLES ====================
# Enable MPS fallback for Apple Silicon compatibility
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

# Disable OpenMP warnings
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Fix SSL certificate verification for macOS
import ssl
import certifi
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

# Set matplotlib backend to Agg (non-GUI) for thread safety
os.environ['MPLBACKEND'] = 'Agg'


def validate_config():
    """Validate configuration settings"""
    errors = []

    if not INPUT_DIR.exists():
        errors.append(f"Input directory does not exist: {INPUT_DIR}")

    if CONFIDENCE_THRESHOLD < 0 or CONFIDENCE_THRESHOLD > 1:
        errors.append(f"CONFIDENCE_THRESHOLD must be between 0 and 1, got {CONFIDENCE_THRESHOLD}")

    if IOU_THRESHOLD < 0 or IOU_THRESHOLD > 1:
        errors.append(f"IOU_THRESHOLD must be between 0 and 1, got {IOU_THRESHOLD}")

    if MIN_OBJECT_AREA < 0:
        errors.append(f"MIN_OBJECT_AREA must be >= 0, got {MIN_OBJECT_AREA}")

    if OUTPUT_FORMAT not in ["rgba", "rgb", "both"]:
        errors.append(f"OUTPUT_FORMAT must be 'rgba', 'rgb', or 'both', got {OUTPUT_FORMAT}")

    return errors


if __name__ == "__main__":
    # Test configuration
    print("Configuration Settings:")
    print(f"  Input directory: {INPUT_DIR}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  SAM model: {SAM_MODEL}")
    print(f"  Device: {DEVICE}")
    print(f"  Min object area: {MIN_OBJECT_AREA}")
    print(f"  Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print(f"  Output format: {OUTPUT_FORMAT}")

    errors = validate_config()
    if errors:
        print("\nConfiguration errors:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("\nConfiguration is valid!")
