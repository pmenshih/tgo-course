"""Лабораторная 6. Задание: assignments/06/README.md в репозитории курса.

Запуск: python lab06/run.py, для CI python lab06/run.py --fast.
Полный прогон запускает llama-server на трех файлах весов из lab06/models/ и пишет журнал запросов.
Быстрый режим сервер не запускает: он пересчитывает показатели по журналу lab06/artifacts/requests.jsonl.
"""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DATA = HERE / "data"
MODELS = HERE / "models"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="режим CI: пересчет показателей по журналу")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    raise NotImplementedError("работа не начата")


if __name__ == "__main__":
    main()
