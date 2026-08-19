"""Загрузка входных данных и запись результата."""
import csv
import json
from pathlib import Path


def resolve_data_dir(data_arg: str) -> Path:
    for candidate in (Path(data_arg), Path(".")):
        if (candidate / "declarations.jsonl").exists():
            return candidate
    raise FileNotFoundError(
        f"declarations.jsonl не найден ни в {data_arg!r}, ни в текущем каталоге"
    )


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_declarations(data_dir: Path) -> list[dict]:
    return load_jsonl(data_dir / "declarations.jsonl")


def load_regulations(data_dir: Path) -> list[dict]:
    regs = load_jsonl(data_dir / "regulations.jsonl")
    for r in regs:
        r["code"] = str(r["code"])  # ведущие нули значимы
    return regs


def write_predictions(path: Path, rows: list[dict]) -> None:
    """rows: [{declaration_id, rank, regulation_id, score}, ...]"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["declaration_id", "rank", "regulation_id", "score"])
        w.writeheader()
        w.writerows(rows)
