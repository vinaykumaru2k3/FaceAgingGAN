import os
import bz2
import gdown
import urllib.request
import ssl
from pathlib import Path

# Disable SSL verification for urllib to prevent self-signed cert errors
ssl._create_default_https_context = ssl._create_unverified_context

def download_file(url, output_path):
    print(f"Downloading {output_path}...")
    urllib.request.urlretrieve(url, output_path)

def extract_bz2(file_path, output_path):
    print(f"Extracting {file_path}...")
    with bz2.BZ2File(file_path, 'rb') as source, open(output_path, 'wb') as dest:
        dest.write(source.read())

def main():
    root_dir = Path(__file__).parent.parent
    
    # 1. Sketch-to-Face pSp Models
    psp_dir = root_dir / "sketch-to-face" / "pretrained_models"
    psp_dir.mkdir(parents=True, exist_ok=True)
    
    psp_models = {
        "psp_celebs_sketch_to_face.pt": "1lB7wk7MwtdxL-LL4Z_T76DuCfk00aSXA",
        "psp_ffhq_frontalization.pt": "1_S4THAzXb-97DbpXmanjHtXRyKxqjARv",
        "psp_celebs_super_resolution.pt": "1ZpmSXBpJ9pFEov6-jjQstAlfYbkebECu",
        "psp_ffhq_toonify.pt": "1YKoiVuFaqdvzDP5CZaqa3k5phL-VDmyz"
    }
    
    for filename, gdrive_id in psp_models.items():
        out_file = psp_dir / filename
        if not out_file.exists():
            gdown.download(id=gdrive_id, output=str(out_file), quiet=False)
        else:
            print(f"Skipping {filename}, already exists.")

    # 3. HRFAE Checkpoint
    hrfae_dir = root_dir / "HRFAE" / "logs" / "001"
    hrfae_dir.mkdir(parents=True, exist_ok=True)
    hrfae_checkpoint = hrfae_dir / "checkpoint"
    
    if not hrfae_checkpoint.exists():
        download_file(
            "https://partage.imt.fr/index.php/s/7DzqFHQggfJDw79/download", 
            str(hrfae_checkpoint)
        )
    else:
        print("Skipping HRFAE checkpoint, already exists.")

    print("\nAll weights downloaded successfully!")

if __name__ == "__main__":
    main()
