#!/bin/bash
set -euo pipefail

# Resolve absolute path of this script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Define HETIONET_PATH relative to repo root
HETIONET_PATH="${SCRIPT_DIR}/../../data/hetionet"
RAW_DIR="${HETIONET_PATH}/raw"

# Make sure the /raw directory exists
mkdir -p "$RAW_DIR"

# Set variables
hetionet_url="https://github.com/hetio/hetionet/raw/main/hetnet/json/hetionet-v1.0.json.bz2"
out_file="$RAW_DIR/hetionet-v1.0.json.bz2"

# Download the file
echo "Downloading Hetionet JSON..."
wget -O "$out_file" "$hetionet_url"

# Extract the .bz2 file and remove it afterwards
echo "Extracting and cleaning up..."
bunzip2 -f "$out_file"

echo "Done. Extracted file is in $RAW_DIR/"
