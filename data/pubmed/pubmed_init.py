import os
import requests
from tqdm import tqdm
import os
import gzip
import shutil
from tqdm import tqdm

# ----------------- Paths -----------------
cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(os.path.dirname(cwd_path))
raw_dir = os.path.join(project_root, "data/pubmed/raw")
xml_dir = os.path.join(project_root, "data/pubmed/xmls")

os.makedirs(xml_dir, exist_ok=True)
os.makedirs(raw_dir, exist_ok=True)


# ----------------- PubMed download config -----------------
# visit https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/
base_url = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/pubmed25n{:04d}.xml.gz"
start_index = 1
end_index = 1274  # inclusive

def download_file(url, raw_dir):
    local_filename = os.path.join(raw_dir, url.split("/")[-1])
    
    # Skip if file already exists
    if os.path.exists(local_filename):
        print(f"Skipped: {local_filename} already exists.")
        return local_filename
    
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total_size = int(r.headers.get('content-length', 0))
            with open(local_filename, 'wb') as f, tqdm(
                total=total_size, unit='B', unit_scale=True, desc=local_filename
            ) as pbar:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        return local_filename
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return None

# ----------------- Download all files -----------------
for i in range(start_index, end_index + 1):
    url = base_url.format(i)
    download_file(url, raw_dir)

print("All downloads completed.")

# Optional: handel error, manually re-download, auto download may pause, leaving some broken files
error_indices = []  # manually marked for re-download, add indices here
for i in error_indices:
    url = base_url.format(i)
    local_file = os.path.join(raw_dir, os.path.basename(url))
    if os.path.exists(local_file):
        os.remove(local_file)
        print(f"Removed old corrupted file: {local_file}")
    download_file(url, raw_dir)
    
print("Error handeling completed.")


def extract_gz_to_xml(gz_path, xml_dir):
    """
    Extract a single .gz file to .xml in the target directory.
    Skips if target already exists and seems valid (>1MB).
    """
    xml_filename = os.path.basename(gz_path).replace(".gz", "")
    xml_path = os.path.join(xml_dir, xml_filename)

    # Skip if already extracted and seems complete
    if os.path.exists(xml_path) and os.path.getsize(xml_path) > 1_000_000:
        print(f"Skipped: {xml_filename} already extracted.")
        return xml_path

    try:
        with gzip.open(gz_path, "rb") as f_in, open(xml_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        print(f"Extracted: {xml_filename}")
        return xml_path
    except Exception as e:
        print(f"Failed to extract {gz_path}: {e}")
        # Remove partial file if error
        if os.path.exists(xml_path):
            os.remove(xml_path)
        return None


# ----------------- Extract All -----------------
gz_files = sorted([f for f in os.listdir(raw_dir) if f.endswith(".gz")])
if not gz_files:
    print("No .gz files found in raw/ — check your download directory.")
else:
    for f in tqdm(gz_files, desc="Extracting .gz files"):
        gz_path = os.path.join(raw_dir, f)
        extract_gz_to_xml(gz_path, xml_dir)

print("\nAll .gz files extracted to:", xml_dir)


