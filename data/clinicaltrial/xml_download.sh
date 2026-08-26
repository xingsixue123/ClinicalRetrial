#!/bin/bash
set -e  # Exit immediately if a command fails

# =========================
# Configuration
# =========================
XML_FOLDER="xmls"
ZIP_FILE="$XML_FOLDER/AllPublicXML.zip"
TRIALS_FOLDER="$XML_FOLDER/trials"
LIST_FILE="$TRIALS_FOLDER/all_xml.txt"

# Replace with your actual XML download link:
XML_URL="https://clinicaltrials.gov/AllPublicXML.zip"

# =========================
# Create folders
# =========================
mkdir -p "$TRIALS_FOLDER"

# =========================
# Download XML archive
# =========================
echo "Downloading XML archive from: $XML_URL"
wget -O "$ZIP_FILE" "$XML_URL"

echo "Download complete: $ZIP_FILE"

# =========================
# Extract and list XML files
# =========================
echo "Extracting XML files..."
unzip -o "$ZIP_FILE" -d "$TRIALS_FOLDER"

echo "Listing all NCT XML files..."
find "$TRIALS_FOLDER" -name "NCT*.xml" | sort > "$LIST_FILE"

echo "XML files extracted and listed in: $LIST_FILE"
