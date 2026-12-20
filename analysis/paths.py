"""All numerical files are generated locally. No archived input files are required."""
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results"
DATA.mkdir(exist_ok=True)
