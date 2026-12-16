import csv
from pathlib import Path


def load_csv(file_path):
    """Читает CSV и возвращает список словарей."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Файл не найден: {path}"
        )

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader)
