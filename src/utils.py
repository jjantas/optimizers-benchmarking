import os
import zipfile
import torch
import numpy as np
import random

def set_seed(seed: int = 42) -> None:
    """
    Sets the seed for reproducibility.
    Args:
        seed (int): The seed value to set.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def extract_zip(zip_path: str, extract_to: str) -> None:
    """
    Extracts a zip file if the destination doesn't exist.
    Args:
        zip_path (str): The path to the zip file.
        extract_to (str): The directory to extract the contents to.
    """
    if not os.path.exists(zip_path):
        print(f"Zip file not found: {zip_path}")
        return
        
    print(f"Extracting {zip_path} to {extract_to}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("Extraction complete.")