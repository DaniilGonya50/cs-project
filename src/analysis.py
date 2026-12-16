from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from load_data import load_csv


BASE = Path(__file__).resolve().parent.parent
DATA_FILE = BASE / "data" / "source.csv"
RESULT_FILE = BASE / "results" / "answers.txt"
CHART_DIR = BASE / "charts"


def to_number(value):
    """Преобразует значение CSV в число; пустые и некорректные значения пропускает."""
    try:
        if value is None or value.strip() == "":
            return None
        return float(value)
    except (ValueError, AttributeError):
        return None
