#!/bin/bash

# SAM Object Detector - Quick Example Script
# This script runs the object detector on the example image

set -e  # Exit on error

echo "======================================================================"
echo "SAM Object Detector - Example Run"
echo "======================================================================"
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if Python 3 is available
if ! command -v python3 &> /dev/null; then
    echo -e "${YELLOW}⚠ Python 3 not found. Please install Python 3.10 or higher.${NC}"
    exit 1
fi

echo -e "${BLUE}Python version:${NC}"
python3 --version
echo ""

# Check if required packages are installed
echo -e "${BLUE}Checking dependencies...${NC}"
python3 -c "import ultralytics, torch, cv2, PIL, numpy" 2>/dev/null
if [ $? -ne 0 ]; then
    echo -e "${YELLOW}⚠ Required packages not found. Installing...${NC}"
    pip3 install -r requirements.txt
    echo ""
fi

# Create input directory if it doesn't exist
if [ ! -d "input" ]; then
    echo -e "${BLUE}Creating input directory...${NC}"
    mkdir -p input
fi

# Copy example image to input directory if it exists
if [ -f "kids_marketplace_home.png" ]; then
    echo -e "${BLUE}Copying example image to input directory...${NC}"
    cp kids_marketplace_home.png input/
    echo -e "${GREEN}✓ Example image ready: kids_marketplace_home.png${NC}"
else
    echo -e "${YELLOW}⚠ Example image not found: kids_marketplace_home.png${NC}"
    echo -e "${YELLOW}  Please place your images in the 'input/' directory${NC}"
fi

echo ""

# Check if there are any images in input directory
IMAGE_COUNT=$(find input -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.bmp" -o -iname "*.webp" \) | wc -l)
if [ "$IMAGE_COUNT" -eq 0 ]; then
    echo -e "${YELLOW}⚠ No images found in input/ directory${NC}"
    echo -e "${YELLOW}  Please add images to process and run this script again${NC}"
    exit 1
fi

echo -e "${GREEN}Found $IMAGE_COUNT image(s) to process${NC}"
echo ""

# Create output directory if it doesn't exist
if [ ! -d "output" ]; then
    mkdir -p output
fi

# Run the detector
echo -e "${BLUE}Starting SAM Object Detector...${NC}"
echo -e "${YELLOW}(First run may take longer while downloading the model)${NC}"
echo ""
echo "======================================================================"
echo ""

python3 sam_object_detector.py

echo ""
echo "======================================================================"
echo -e "${GREEN}✓ Processing complete!${NC}"
echo ""
echo -e "${BLUE}Results saved to: ${GREEN}output/${NC}"
echo ""
echo "To view results:"
echo "  1. Open the 'output/' folder"
echo "  2. Each processed image has its own subfolder"
echo "  3. Objects are saved as transparent PNG files"
echo ""
echo -e "${BLUE}Next steps:${NC}"
echo "  - Add more images to 'input/' and run this script again"
echo "  - Customize settings in 'config.py'"
echo "  - Read 'README.md' for more options"
echo ""
echo "======================================================================"
