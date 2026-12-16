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


def calculate_statistics(data):
    """Вычисляет шесть показателей, предусмотренных заданием."""
    home_goals_values = []
    total_goals_per_match = []

    team_goals = defaultdict(int)
    monthly_goals = defaultdict(int)

    home_goals_total = 0
    away_goals_total = 0

    for row in data:
        home_goals = to_number(row.get("FTHG"))
        away_goals = to_number(row.get("FTAG"))

        if home_goals is None or away_goals is None:
            continue

        home_goals = int(home_goals)
        away_goals = int(away_goals)

        # Пункт 2: среднее по одному числовому столбцу CSV (FTHG).
        home_goals_values.append(home_goals)

        # Пункт 6: показатель, которого нет в CSV в готовом виде.
        total_goals_per_match.append(home_goals + away_goals)

        # Пункт 3: суммарные голы каждой команды.
        home_team = row.get("HomeTeam", "").strip()
        away_team = row.get("AwayTeam", "").strip()
        if home_team:
            team_goals[home_team] += home_goals
        if away_team:
            team_goals[away_team] += away_goals

        # Пункт 4: суммарные голы по месяцам.
        month = get_month(row.get("Date", ""))
        if month:
            monthly_goals[month] += home_goals + away_goals

        # Пункт 5: сравнение двух групп — хозяев и гостей.
        home_goals_total += home_goals
        away_goals_total += away_goals

    if not home_goals_values:
        raise ValueError("В CSV нет строк с корректными значениями FTHG и FTAG.")

    best_team = max(team_goals, key=team_goals.get) if team_goals else "Нет данных"

    average_home_goals = sum(home_goals_values) / len(home_goals_values)
    average_total_goals = sum(total_goals_per_match) / len(total_goals_per_match)

    return {
        "rows_read": len(data),
        "average_home_goals": average_home_goals,
        "best_team": best_team,
        "team_goals": dict(team_goals),
        "monthly_goals": dict(sorted(monthly_goals.items())),
        "home_goals_total": home_goals_total,
        "away_goals_total": away_goals_total,
        "average_total_goals": average_total_goals,
        "total_goals_per_match": total_goals_per_match,
    }


def numpy_analysis(data):
    # Одномерный массив из одного числового столбца CSV: FTHG.
    home_goals = [
        value for row in data
        if (value := to_number(row.get("FTHG"))) is not None
    ]
    values = np.array(home_goals, dtype=float)

    print("\n--- NumPy: одномерный массив FTHG ---")
    print("Форма массива:", values.shape)
    if values.size:
        average = values.mean()
        print("Среднее и максимум:", average, values.max())
        above_average = values[values > average]
        print("Количество значений выше среднего:", len(above_average))
    else:
        print("В столбце FTHG нет корректных числовых значений.")

    # Двумерная таблица из двух числовых столбцов CSV: HS и AS.
    shots_rows = []
    for row in data:
        home_shots = to_number(row.get("HS"))
        away_shots = to_number(row.get("AS"))
        if home_shots is not None and away_shots is not None:
            shots_rows.append([home_shots, away_shots])

    table = np.array(shots_rows, dtype=float).reshape((-1, 2))
    print("\n--- NumPy: двумерная таблица HS и AS ---")
    print("Форма таблицы:", table.shape)
    print("Первые три строки и два столбца:")
    print(table[:3, :2])
