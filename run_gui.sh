#!/bin/bash

# SAM Object Detector GUI Launcher
# Launch the graphical user interface for SAM object detection

set -e

echo "======================================================================"
echo "Launching SAM Object Detector GUI"
echo "======================================================================"
echo ""

# Check if Python 3 is available
if ! command -v python3 &> /dev/null; then
    echo "⚠ Python 3 not found. Please install Python 3.10 or higher."
    exit 1
fi

# Check if required packages are installed
echo "Checking dependencies..."
python3 -c "import ultralytics, torch, cv2, PIL, numpy, tkinter" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠ Required packages not found. Installing..."
    pip3 install -r requirements.txt
    echo ""
fi

# Launch GUI
echo "Starting GUI..."
echo ""
python3 sam_gui.py
