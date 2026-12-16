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


def get_month(date):
    """Возвращает месяц в формате ГГГГ-ММ."""
    try:
        day, month, year = date.strip().split("/")
        year = int(year)

        # В нашем наборе данных двухзначные годы относятся к 2000-м.
        if year < 100:
            year += 2000

        month = int(month)
        if not 1 <= month <= 12:
            return None

        return f"{year:04d}-{month:02d}"
    except (ValueError, AttributeError):
        return None
