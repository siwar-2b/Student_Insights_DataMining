from pathlib import Path
import io
import zipfile
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
LOCAL_FILE = DATA_DIR / "student-mat.csv"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

def load_data(uploaded_file=None):
    """Charge un CSV fourni, un fichier local, ou télécharge l'archive UCI."""
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file, sep=";")
    if LOCAL_FILE.exists():
        return pd.read_csv(LOCAL_FILE, sep=";")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    response = requests.get(UCI_ZIP_URL, timeout=30)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        candidates = [n for n in archive.namelist() if n.lower().endswith("student-mat.csv")]
        if not candidates:
            raise FileNotFoundError("student-mat.csv introuvable dans l'archive UCI.")
        raw = archive.read(candidates[0])
    LOCAL_FILE.write_bytes(raw)
    return pd.read_csv(LOCAL_FILE, sep=";")
