#!/bin/bash
# ============================================================
# Generate the 3×3 SUMO network files
# Use netconvert to merge the node, edge and type files into a .net.xml
#netconvert --node-files="D:\cardemo22\sumo_net3\grid3x3.nod.xml" --edge-files="D:\cardemo22\sumo_net3\grid3x3.edg.xml" --type-files="D:\cardemo22\sumo_net3\grid3x3.typ.xml" --output-file=grid3x3.net.xml --tls.guess=true --tls.default-type=static --no-turnarounds=true
# Visualize the network: sumo-gui -c sumo_net3/grid3x3.sumocfg
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================="
echo "  Generating 3×3 grid network (custom path)..."
echo "========================================="

# Check whether netconvert is available
if ! command -v netconvert &> /dev/null; then
    echo "[ERROR] netconvert not found!"
    echo "Please install SUMO and set the SUMO_HOME environment variable"
    exit 1
fi

# Define the output path and file name
OUTPUT_PATH="D:\cardemo22\sumo_net3\grid3x3.net.xml"

# Generate the network file with netconvert (key change)
netconvert \
    --node-files=grid3x3.nod.xml \
    --edge-files=grid3x3.edg.xml \
    --type-files=grid3x3.typ.xml \
    --output-file="$OUTPUT_PATH" \  # Changed this line to specify the full path
    --tls.guess=true \
    --tls.default-type=static \
    --no-turnarounds=true

if [ $? -eq 0 ]; then
    echo "[SUCCESS] Network file generated at: $OUTPUT_PATH"
else
    echo "[ERROR] Network generation failed, please check the XML file format or path permissions"
    exit 1
fi