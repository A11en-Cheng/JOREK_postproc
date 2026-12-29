#!/bin/bash

# Batch script for plotting Poincare diagrams from multiple iplane directories
# Usage: ./batch_poincare.sh [input_dir] [output_dir] [boundary_file]
#
# Example: ./batch_poincare.sh poincare_out_145_4400_2keV_electron ./poincare_plots wallcontour_updated.dat

set -e  # Exit on error

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Input parameters
INPUT_DIR="${1:-.}"
OUTPUT_DIR="${2:-.}"
BOUNDARY_FILE="${3:-wallcontour_updated.dat}"
PYTHON_SCRIPT="${SCRIPT_DIR}/redundent/plot_poincare.py"

# Validate inputs
if [ ! -d "$INPUT_DIR" ]; then
    echo "Error: Input directory '$INPUT_DIR' does not exist"
    exit 1
fi

if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "Error: Python script '$PYTHON_SCRIPT' not found"
    exit 1
fi

if [ ! -f "$BOUNDARY_FILE" ]; then
    echo "Error: Boundary file '$BOUNDARY_FILE' not found"
    exit 1
fi

# Convert to absolute paths
BOUNDARY_FILE="$(cd "$(dirname "$BOUNDARY_FILE")" && pwd)/$(basename "$BOUNDARY_FILE")"
INPUT_DIR="$(cd "$INPUT_DIR" && pwd)"

# Create output directory structure
mkdir -p "$OUTPUT_DIR"

# Counter for processed directories
count=0

# Find all iplane_* directories within the input directory
while IFS= read -r iplane_dir; do
    # Check if the directory contains both h5 files
    if [ ! -f "$iplane_dir/poincare.h5" ] || [ ! -f "$iplane_dir/poincare1.h5" ]; then
        echo "Skipping $iplane_dir (missing h5 files)"
        continue
    fi
    
    # Extract iplane name from directory
    iplane_name=$(basename "$iplane_dir")
    
    echo "Processing: $iplane_name"

    # Call Python script with arguments; save directly into OUTPUT_DIR
    python3 "$PYTHON_SCRIPT" \
        --source-dir "$iplane_dir" \
        --output-dir "$OUTPUT_DIR" \
        --boundary-file "$BOUNDARY_FILE" \
        --iplane-name "$iplane_name"
    
    ((count++))
done < <(find "$INPUT_DIR" -mindepth 1 -maxdepth 2 -type d \( -name "iplane_*" -o -name "iplane*" \) | sort)

echo ""
echo "=========================================="
echo "Batch processing completed!"
echo "Processed $count iplane directories"
echo "Output saved to: $OUTPUT_DIR"
echo "=========================================="
