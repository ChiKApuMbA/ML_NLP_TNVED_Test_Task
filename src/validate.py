"""Строгий валидатор формата out/predictions.csv.

Ошибки формата по заданию - hard fail: отсутствующие строки, неизвестные ID,
повторные регуляции/ранги, неконечные скоры. Валидатор запускается автоматически
после генерации файла.
"""
import csv
import math
from pathlib import Path


def validate_predictions(
    path: Path, declaration_ids: set[str], regulation_ids: set[str], top_n: int = 10
) -> None:
    errors: list[str] = []
    per_decl: dict[str, list[dict]] = {}

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["declaration_id", "rank", "regulation_id", "score"]:
            raise SystemExit(f"ВАЛИДАЦИЯ: неверные колонки: {reader.fieldnames}")
        for i, row in enumerate(reader, 2):
            per_decl.setdefault(row["declaration_id"], []).append(row)
            if row["declaration_id"] not in declaration_ids:
                errors.append(f"строка {i}: неизвестный declaration_id {row['declaration_id']}")
            if row["regulation_id"] not in regulation_ids:
                errors.append(f"строка {i}: неизвестный regulation_id {row['regulation_id']}")
            try:
                if not math.isfinite(float(row["score"])):
                    errors.append(f"строка {i}: score не конечен: {row['score']}")
            except ValueError:
                errors.append(f"строка {i}: score не число: {row['score']}")

    missing = declaration_ids - per_decl.keys()
    if missing:
        errors.append(f"нет строк для деклараций: {sorted(missing)[:5]}...")

    for did, rows in per_decl.items():
        ranks = [int(r["rank"]) for r in rows]
        reg_ids = [r["regulation_id"] for r in rows]
        if sorted(ranks) != list(range(1, top_n + 1)):
            errors.append(f"{did}: ранги не 1..{top_n}: {sorted(ranks)}")
        if len(set(reg_ids)) != len(reg_ids):
            errors.append(f"{did}: повторные регуляции")
        by_rank = sorted(rows, key=lambda r: int(r["rank"]))
        scores = [float(r["score"]) for r in by_rank]
        if any(a < b for a, b in zip(scores, scores[1:])):
            errors.append(f"{did}: score растёт с рангом (нарушена монотонность)")

    if errors:
        raise SystemExit("ВАЛИДАЦИЯ ПРОВАЛЕНА:\n" + "\n".join(f"  - {e}" for e in errors[:20]))
    print(f"валидация OK: {len(per_decl)} деклараций x {top_n} строк")
