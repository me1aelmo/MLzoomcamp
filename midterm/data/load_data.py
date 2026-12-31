import kagglehub
import shutil
from pathlib import Path

path = kagglehub.dataset_download("elikplim/eergy-efficiency-dataset")
dst  = Path(__file__).resolve().parent 
shutil.copytree(path, dst, dirs_exist_ok=True)