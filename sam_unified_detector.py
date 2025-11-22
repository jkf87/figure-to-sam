#!/usr/bin/env python3
"""
Unified SAM Object Detector - Supports both SAM2.1 and SAM3
Automatically selects the appropriate backend based on configuration
"""

import config


def create_detector(model_backend: str = None, **kwargs):
    """
    Factory function to create the appropriate SAM detector

    Args:
        model_backend: Either "sam3" or "sam2.1" (default from config)
        **kwargs: Additional arguments to pass to the detector

    Returns:
        Detector instance (either SAM3Detector or SAMObjectDetector)
    """
    backend = model_backend or config.MODEL_BACKEND

    if backend == "sam3":
        from sam3_detector import SAM3Detector
        return SAM3Detector(**kwargs)
    elif backend == "sam2.1":
        from sam_object_detector import SAMObjectDetector
        # Pass SAM2_MODEL instead of model_name
        if 'model_name' not in kwargs:
            kwargs['model_name'] = config.SAM2_MODEL
        return SAMObjectDetector(**kwargs)
    else:
        raise ValueError(f"Unknown model backend: {backend}. Must be 'sam3' or 'sam2.1'")


def main():
    """Main entry point with unified interface"""
    import sys

    print("=" * 60)
    print("Unified SAM Object Detector")
    print(f"Using backend: {config.MODEL_BACKEND}")
    print("=" * 60)

    # Validate configuration
    errors = config.validate_config()
    if errors:
        print("\n✗ Configuration errors:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)

    # Create detector using factory
    detector = create_detector()

    # Load model
    detector.load_model()

    # Process images
    stats = detector.process_directory(config.INPUT_DIR, config.OUTPUT_DIR)

    if stats:
        detector.print_summary(stats)

    print("\n✓ Done!")


if __name__ == "__main__":
    main()
