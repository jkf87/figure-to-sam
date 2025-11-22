#!/usr/bin/env python3
"""
SAM Object Detector GUI
User-friendly interface for automatic object detection and extraction
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
from pathlib import Path
import gc
import os
from datetime import datetime

import torch
import cv2
import numpy as np
from PIL import Image, ImageTk

import config
from sam_unified_detector import create_detector
from pdf_utils import pdf_to_images, is_pdf_file, get_pdf_page_count


class SAMDetectorGUI:
    """GUI Application for SAM Object Detector"""

    def __init__(self, root):
        self.root = root
        self.root.title("SAM Object Detector - M4 Mac Optimized")
        self.root.geometry("1200x900")

        # Variables
        self.image_paths = []
        self.pdf_temp_images = []  # Track PDF-generated images for cleanup
        self.detector = None
        self.is_processing = False
        self.output_base_dir = Path("output")

        # Configuration variables
        self.backend_var = tk.StringVar(value=config.MODEL_BACKEND)
        self.sam2_model_var = tk.StringVar(value=config.SAM2_MODEL)
        self.sam3_model_var = tk.StringVar(value=config.SAM3_MODEL)
        self.device_var = tk.StringVar(value="auto")
        self.min_area_var = tk.IntVar(value=100)
        self.confidence_var = tk.DoubleVar(value=0.25)
        self.iou_var = tk.DoubleVar(value=0.7)
        self.output_format_var = tk.StringVar(value="rgba")
        self.crop_bbox_var = tk.BooleanVar(value=True)
        self.crop_padding_var = tk.IntVar(value=10)
        self.save_viz_var = tk.BooleanVar(value=True)
        self.save_mask_var = tk.BooleanVar(value=False)

        # Setup GUI
        self.setup_gui()

        # Set environment variables for MPS
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
        os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

    def setup_gui(self):
        """Setup the GUI layout"""
        # Configure style
        style = ttk.Style()
        style.theme_use('aqua')  # macOS native theme

        # Main container with padding
        main_container = ttk.Frame(self.root, padding="10")
        main_container.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Configure grid weights for resizing
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_container.columnconfigure(0, weight=1)
        main_container.columnconfigure(1, weight=2)
        main_container.rowconfigure(2, weight=1)

        # Create sections
        self.create_header(main_container)
        self.create_config_panel(main_container)
        self.create_image_panel(main_container)
        self.create_control_panel(main_container)
        self.create_log_panel(main_container)
        self.create_status_bar(main_container)

    def create_header(self, parent):
        """Create header section"""
        header_frame = ttk.Frame(parent)
        header_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))

        title_label = ttk.Label(
            header_frame,
            text="🎯 SAM Object Detector",
            font=("Helvetica", 20, "bold")
        )
        title_label.pack(side=tk.LEFT)

        subtitle_label = ttk.Label(
            header_frame,
            text="M4 Mac Optimized • SAM2.1 • PDF Support",
            font=("Helvetica", 10),
            foreground="gray"
        )
        subtitle_label.pack(side=tk.LEFT, padx=(10, 0))

    def create_config_panel(self, parent):
        """Create configuration panel"""
        config_frame = ttk.LabelFrame(parent, text="⚙️ Settings", padding="5")
        config_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))

        row = 0

        # Backend selection
        ttk.Label(config_frame, text="Backend:").grid(row=row, column=0, sticky=tk.W, pady=2)
        backend_combo = ttk.Combobox(
            config_frame,
            textvariable=self.backend_var,
            values=["sam3", "sam2.1"],
            state="readonly",
            width=15
        )
        backend_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        backend_combo.bind('<<ComboboxSelected>>', lambda e: self.on_backend_change())
        ttk.Label(config_frame, text="(SAM3 = latest)", foreground="gray", font=("Helvetica", 9)).grid(
            row=row, column=2, sticky=tk.W, padx=(5, 0)
        )
        row += 1

        # SAM2.1 Model selection (conditional)
        ttk.Label(config_frame, text="SAM2.1 Model:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.sam2_model_combo = ttk.Combobox(
            config_frame,
            textvariable=self.sam2_model_var,
            values=["sam2.1_t.pt", "sam2.1_s.pt", "sam2.1_b.pt", "sam2.1_l.pt"],
            state="readonly",
            width=15
        )
        self.sam2_model_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        self.sam2_model_label = ttk.Label(config_frame, text="(Base = balanced)", foreground="gray", font=("Helvetica", 9))
        self.sam2_model_label.grid(row=row, column=2, sticky=tk.W, padx=(5, 0))
        row += 1

        # SAM3 Model selection (conditional)
        ttk.Label(config_frame, text="SAM3 Model:").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.sam3_model_combo = ttk.Combobox(
            config_frame,
            textvariable=self.sam3_model_var,
            values=["facebook/sam3"],
            state="readonly",
            width=15
        )
        self.sam3_model_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        self.sam3_model_label = ttk.Label(config_frame, text="(HuggingFace)", foreground="gray", font=("Helvetica", 9))
        self.sam3_model_label.grid(row=row, column=2, sticky=tk.W, padx=(5, 0))
        row += 1

        # Device selection
        ttk.Label(config_frame, text="Device:").grid(row=row, column=0, sticky=tk.W, pady=2)
        device_combo = ttk.Combobox(
            config_frame,
            textvariable=self.device_var,
            values=["auto", "mps", "cpu"],
            state="readonly",
            width=15
        )
        device_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1

        # Separator
        ttk.Separator(config_frame, orient=tk.HORIZONTAL).grid(
            row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5
        )
        row += 1

        # Min object area
        ttk.Label(config_frame, text="Min Area (px):").grid(row=row, column=0, sticky=tk.W, pady=2)
        area_spinbox = ttk.Spinbox(
            config_frame,
            from_=10,
            to=5000,
            textvariable=self.min_area_var,
            width=15
        )
        area_spinbox.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1

        # Confidence threshold
        ttk.Label(config_frame, text="Confidence:").grid(row=row, column=0, sticky=tk.W, pady=2)
        conf_frame = ttk.Frame(config_frame)
        conf_frame.grid(row=row, column=1, columnspan=2, sticky=(tk.W, tk.E), pady=2)
        conf_scale = ttk.Scale(
            conf_frame,
            from_=0.1,
            to=0.9,
            variable=self.confidence_var,
            orient=tk.HORIZONTAL,
            command=lambda v: self.confidence_label.config(text=f"{float(v):.2f}")
        )
        conf_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.confidence_label = ttk.Label(conf_frame, text="0.25", width=5)
        self.confidence_label.pack(side=tk.LEFT, padx=(5, 0))
        row += 1

        # IoU threshold
        ttk.Label(config_frame, text="IoU:").grid(row=row, column=0, sticky=tk.W, pady=2)
        iou_frame = ttk.Frame(config_frame)
        iou_frame.grid(row=row, column=1, columnspan=2, sticky=(tk.W, tk.E), pady=2)
        iou_scale = ttk.Scale(
            iou_frame,
            from_=0.1,
            to=0.9,
            variable=self.iou_var,
            orient=tk.HORIZONTAL,
            command=lambda v: self.iou_label.config(text=f"{float(v):.2f}")
        )
        iou_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.iou_label = ttk.Label(iou_frame, text="0.70", width=5)
        self.iou_label.pack(side=tk.LEFT, padx=(5, 0))
        row += 1

        # Separator
        ttk.Separator(config_frame, orient=tk.HORIZONTAL).grid(
            row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5
        )
        row += 1

        # Output format
        ttk.Label(config_frame, text="Output Format:").grid(row=row, column=0, sticky=tk.W, pady=2)
        format_combo = ttk.Combobox(
            config_frame,
            textvariable=self.output_format_var,
            values=["rgba", "rgb", "both"],
            state="readonly",
            width=15
        )
        format_combo.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1

        # Crop to bbox
        crop_check = ttk.Checkbutton(
            config_frame,
            text="Crop to bounding box",
            variable=self.crop_bbox_var
        )
        crop_check.grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=2)
        row += 1

        # Crop padding
        ttk.Label(config_frame, text="Crop Padding:").grid(row=row, column=0, sticky=tk.W, pady=2)
        padding_spinbox = ttk.Spinbox(
            config_frame,
            from_=0,
            to=100,
            textvariable=self.crop_padding_var,
            width=15
        )
        padding_spinbox.grid(row=row, column=1, sticky=(tk.W, tk.E), pady=2)
        row += 1

        # Save visualization
        viz_check = ttk.Checkbutton(
            config_frame,
            text="Save visualization",
            variable=self.save_viz_var
        )
        viz_check.grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=2)
        row += 1

        # Save binary masks
        mask_check = ttk.Checkbutton(
            config_frame,
            text="Save binary masks",
            variable=self.save_mask_var
        )
        mask_check.grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=2)
        row += 1

        # Preset buttons
        ttk.Separator(config_frame, orient=tk.HORIZONTAL).grid(
            row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5
        )
        row += 1

        preset_frame = ttk.Frame(config_frame)
        preset_frame.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E))

        ttk.Button(
            preset_frame,
            text="🚀 Fast",
            command=self.preset_fast,
            width=10
        ).pack(side=tk.LEFT, padx=2)

        ttk.Button(
            preset_frame,
            text="⚖️ Balanced",
            command=self.preset_balanced,
            width=10
        ).pack(side=tk.LEFT, padx=2)

        ttk.Button(
            preset_frame,
            text="⭐ Quality",
            command=self.preset_quality,
            width=10
        ).pack(side=tk.LEFT, padx=2)

    def create_image_panel(self, parent):
        """Create image selection panel"""
        image_frame = ttk.LabelFrame(parent, text="📁 Images", padding="10")
        image_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0))
        image_frame.columnconfigure(0, weight=1)
        image_frame.rowconfigure(1, weight=1)

        # Button frame
        button_frame = ttk.Frame(image_frame)
        button_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))

        ttk.Button(
            button_frame,
            text="➕ Add Image(s)",
            command=self.add_images
        ).pack(side=tk.LEFT, padx=(0, 5))

        ttk.Button(
            button_frame,
            text="🗑️ Clear All",
            command=self.clear_images
        ).pack(side=tk.LEFT, padx=(0, 5))

        self.image_count_label = ttk.Label(button_frame, text="0 images", foreground="gray")
        self.image_count_label.pack(side=tk.RIGHT)

        # Image listbox with scrollbar
        list_frame = ttk.Frame(image_frame)
        list_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL)
        self.image_listbox = tk.Listbox(
            list_frame,
            yscrollcommand=scrollbar.set,
            selectmode=tk.EXTENDED,
            height=10
        )
        scrollbar.config(command=self.image_listbox.yview)

        self.image_listbox.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))

        # Remove selected button
        ttk.Button(
            image_frame,
            text="➖ Remove Selected",
            command=self.remove_selected_images
        ).grid(row=2, column=0, sticky=tk.W, pady=(10, 0))

    def create_control_panel(self, parent):
        """Create control buttons panel"""
        control_frame = ttk.Frame(parent, padding="10")
        control_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))

        # Process button (large and prominent)
        self.process_button = ttk.Button(
            control_frame,
            text="▶️ Start Processing",
            command=self.start_processing,
            style="Accent.TButton"
        )
        self.process_button.pack(side=tk.LEFT, padx=(0, 10))

        # Stop button
        self.stop_button = ttk.Button(
            control_frame,
            text="⏹️ Stop",
            command=self.stop_processing,
            state=tk.DISABLED
        )
        self.stop_button.pack(side=tk.LEFT, padx=(0, 10))

        # Open output folder button
        ttk.Button(
            control_frame,
            text="📂 Open Output Folder",
            command=self.open_output_folder
        ).pack(side=tk.LEFT)

        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(
            control_frame,
            variable=self.progress_var,
            maximum=100,
            mode='determinate',
            length=200
        )
        self.progress_bar.pack(side=tk.RIGHT, padx=(10, 0))

    def create_log_panel(self, parent):
        """Create log output panel"""
        log_frame = ttk.LabelFrame(parent, text="📝 Log", padding="10")
        log_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        # Scrolled text widget for logs
        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            height=8,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Monaco", 9)
        )
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Clear log button
        ttk.Button(
            log_frame,
            text="Clear Log",
            command=self.clear_log
        ).grid(row=1, column=0, sticky=tk.W, pady=(5, 0))

    def create_status_bar(self, parent):
        """Create status bar"""
        self.status_label = ttk.Label(
            parent,
            text="Ready",
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        self.status_label.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(5, 0))

    def on_backend_change(self):
        """Handle backend selection change"""
        backend = self.backend_var.get()

        # Show/hide appropriate model selector
        if backend == "sam3":
            self.sam2_model_combo.config(state=tk.DISABLED)
            self.sam3_model_combo.config(state="readonly")
        else:  # sam2.1
            self.sam2_model_combo.config(state="readonly")
            self.sam3_model_combo.config(state=tk.DISABLED)

        self.log(f"Switched to {backend} backend")

    # Preset configurations
    def preset_fast(self):
        """Apply fast preset"""
        if self.backend_var.get() == "sam2.1":
            self.sam2_model_var.set("sam2.1_t.pt")
        self.min_area_var.set(500)
        self.confidence_var.set(0.30)
        self.iou_var.set(0.7)
        self.log("Applied Fast preset: Smaller model, larger min area")

    def preset_balanced(self):
        """Apply balanced preset"""
        if self.backend_var.get() == "sam2.1":
            self.sam2_model_var.set("sam2.1_b.pt")
        self.min_area_var.set(100)
        self.confidence_var.set(0.25)
        self.iou_var.set(0.7)
        self.log("Applied Balanced preset: Default settings")

    def preset_quality(self):
        """Apply quality preset"""
        if self.backend_var.get() == "sam2.1":
            self.sam2_model_var.set("sam2.1_l.pt")
        self.min_area_var.set(50)
        self.confidence_var.set(0.20)
        self.iou_var.set(0.7)
        self.log("Applied Quality preset: Higher quality, lower thresholds")

    # Image management
    def add_images(self):
        """Add images or PDFs to process"""
        file_paths = filedialog.askopenfilenames(
            title="Select Images or PDFs",
            filetypes=[
                ("Images and PDFs", "*.png *.jpg *.jpeg *.bmp *.webp *.tiff *.pdf"),
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.webp *.tiff"),
                ("PDF files", "*.pdf"),
                ("All files", "*.*")
            ]
        )

        if file_paths:
            added_count = 0
            for path in file_paths:
                path_obj = Path(path)

                # Handle PDF files
                if is_pdf_file(path_obj):
                    try:
                        # Get page count
                        page_count = get_pdf_page_count(path_obj)
                        self.log(f"Converting PDF: {path_obj.name} ({page_count} pages)...")

                        # Convert PDF to images
                        image_paths = pdf_to_images(path_obj, dpi=200)

                        # Add converted images
                        for img_path in image_paths:
                            if img_path not in self.image_paths:
                                self.image_paths.append(img_path)
                                self.pdf_temp_images.append(img_path)  # Track for cleanup
                                self.image_listbox.insert(tk.END, f"📄 {img_path.name}")
                                added_count += 1

                        self.log(f"✓ Converted {len(image_paths)} pages from {path_obj.name}")

                    except Exception as e:
                        self.log(f"✗ Error converting PDF {path_obj.name}: {e}")
                        messagebox.showerror("PDF Error", f"Failed to convert {path_obj.name}:\n{e}")

                # Handle image files
                else:
                    if path_obj not in self.image_paths:
                        self.image_paths.append(path_obj)
                        self.image_listbox.insert(tk.END, path_obj.name)
                        added_count += 1

            self.update_image_count()
            if added_count > 0:
                self.log(f"Added {added_count} image(s)")

    def clear_images(self):
        """Clear all images"""
        self.image_paths.clear()
        self.image_listbox.delete(0, tk.END)
        self.update_image_count()
        self.log("Cleared all images")

    def remove_selected_images(self):
        """Remove selected images from list"""
        selected_indices = self.image_listbox.curselection()
        if not selected_indices:
            return

        # Remove in reverse order to maintain indices
        for index in reversed(selected_indices):
            self.image_listbox.delete(index)
            self.image_paths.pop(index)

        self.update_image_count()
        self.log(f"Removed {len(selected_indices)} image(s)")

    def update_image_count(self):
        """Update image count label"""
        count = len(self.image_paths)
        self.image_count_label.config(text=f"{count} image{'s' if count != 1 else ''}")

    # Processing
    def start_processing(self):
        """Start processing images"""
        if not self.image_paths:
            messagebox.showwarning("No Images", "Please add images to process first.")
            return

        if self.is_processing:
            messagebox.showwarning("Already Processing", "Processing is already in progress.")
            return

        # Update UI state
        self.is_processing = True
        self.process_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.update_status("Processing...")

        # Start processing in separate thread
        processing_thread = threading.Thread(target=self.process_images, daemon=True)
        processing_thread.start()

    def stop_processing(self):
        """Stop processing"""
        self.is_processing = False
        self.update_status("Stopping...")
        self.log("Stop requested by user")

    def process_images(self):
        """Process all images (runs in separate thread)"""
        try:
            # Initialize detector with current settings
            self.log(f"Initializing {self.backend_var.get().upper()} detector...")

            # Get model name based on backend
            backend = self.backend_var.get()
            if backend == "sam3":
                model_name = self.sam3_model_var.get()
            else:  # sam2.1
                model_name = self.sam2_model_var.get()

            self.detector = create_detector(
                model_backend=backend,
                model_name=model_name if backend == "sam2.1" else None,
                device=self.device_var.get()
            )

            # Apply configuration
            import config as cfg
            cfg.MIN_OBJECT_AREA = self.min_area_var.get()
            cfg.CONFIDENCE_THRESHOLD = self.confidence_var.get()
            cfg.IOU_THRESHOLD = self.iou_var.get()
            cfg.OUTPUT_FORMAT = self.output_format_var.get()
            cfg.CROP_TO_BBOX = self.crop_bbox_var.get()
            cfg.CROP_PADDING = self.crop_padding_var.get()
            cfg.SAVE_VISUALIZATION = self.save_viz_var.get()
            cfg.SAVE_BINARY_MASKS = self.save_mask_var.get()
            cfg.VERBOSE = False  # Disable verbose for cleaner GUI logs

            # Load model
            self.detector.load_model()
            self.log("✓ Model loaded successfully")

            # Process each image
            total_images = len(self.image_paths)
            total_objects = 0

            for idx, image_path in enumerate(self.image_paths):
                if not self.is_processing:
                    self.log("Processing stopped by user")
                    break

                # Update progress
                progress = (idx / total_images) * 100
                self.root.after(0, lambda p=progress: self.progress_var.set(p))

                self.log(f"\n[{idx + 1}/{total_images}] Processing: {image_path.name}")
                self.update_status(f"Processing {idx + 1}/{total_images}: {image_path.name}")

                try:
                    num_objects, elapsed_time = self.detector.process_image(
                        image_path,
                        self.output_base_dir
                    )

                    total_objects += num_objects
                    self.log(f"  ✓ Found {num_objects} objects in {elapsed_time:.1f}s")

                    # Memory cleanup
                    gc.collect()
                    if self.detector.device == "mps":
                        torch.mps.empty_cache()

                except Exception as e:
                    self.log(f"  ✗ Error: {str(e)}")
                    continue

            # Complete
            self.root.after(0, lambda: self.progress_var.set(100))

            if self.is_processing:  # Only show summary if not stopped
                self.log("\n" + "=" * 50)
                self.log("PROCESSING COMPLETE")
                self.log("=" * 50)
                self.log(f"Processed: {idx + 1}/{total_images} images")
                self.log(f"Total objects extracted: {total_objects}")
                self.log(f"Output directory: {self.output_base_dir}/")
                self.log("=" * 50)

                self.update_status("Complete!")

                # Show completion message
                self.root.after(0, lambda: messagebox.showinfo(
                    "Processing Complete",
                    f"Successfully processed {idx + 1} images.\n"
                    f"Extracted {total_objects} objects.\n\n"
                    f"Results saved to: {self.output_base_dir}/"
                ))

        except Exception as e:
            self.log(f"\n✗ Error during processing: {str(e)}")
            self.update_status("Error")
            self.root.after(0, lambda: messagebox.showerror(
                "Processing Error",
                f"An error occurred:\n{str(e)}"
            ))

        finally:
            # Reset UI state
            self.is_processing = False
            self.root.after(0, lambda: self.process_button.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.stop_button.config(state=tk.DISABLED))
            if self.update_status != "Complete!":
                self.update_status("Ready")

    def open_output_folder(self):
        """Open output folder in Finder"""
        output_path = self.output_base_dir.absolute()
        if output_path.exists():
            os.system(f'open "{output_path}"')
            self.log(f"Opened output folder: {output_path}")
        else:
            messagebox.showwarning(
                "Folder Not Found",
                f"Output folder does not exist yet:\n{output_path}"
            )

    # Logging
    def log(self, message):
        """Add message to log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_message = f"[{timestamp}] {message}\n"

        def append_log():
            self.log_text.config(state=tk.NORMAL)
            self.log_text.insert(tk.END, log_message)
            self.log_text.see(tk.END)  # Auto-scroll to bottom
            self.log_text.config(state=tk.DISABLED)

        # Call from main thread
        if threading.current_thread() == threading.main_thread():
            append_log()
        else:
            self.root.after(0, append_log)

    def clear_log(self):
        """Clear log text"""
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete(1.0, tk.END)
        self.log_text.config(state=tk.DISABLED)

    def update_status(self, message):
        """Update status bar"""
        def update():
            self.status_label.config(text=message)

        if threading.current_thread() == threading.main_thread():
            update()
        else:
            self.root.after(0, update)


def main():
    """Main entry point"""
    root = tk.Tk()
    app = SAMDetectorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
