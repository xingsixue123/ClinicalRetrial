!/bin/bash
set -e  # exit immediately on error

# Define directories
RAW_DIR="./raw"
CSV_DIR="./csv"
ZIP_FILE="$RAW_DIR/trial-failure-reason-identification.zip"
URL="https://zenodo.org/records/15455785/files/trial-failure-reason-identification.zip?download=1"

# Create directories if they don't exist
mkdir -p "$RAW_DIR"
mkdir -p "$CSV_DIR"

echo "Downloading ZIP file to $ZIP_FILE..."
wget -O "$ZIP_FILE" "$URL"

echo "Extracting ZIP to $RAW_DIR..."
unzip -o "$ZIP_FILE" -d "$RAW_DIR"

echo "Done!"
