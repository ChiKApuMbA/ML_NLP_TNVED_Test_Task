"""Регрессионная проверка на GOLD — 12 вручную проверенных пар декларация->регуляция.

Это НЕ обучающая разметка и НЕ скрытые метки задания: набор собран ручным
разбором в eda.ipynb (разделы 5 и 8) и используется только как smoke-test,
что порт пайплайна в run.py не сломал качество относительно блокнота.

    python scripts/eval_gold.py out/predictions.csv
"""
import csv
import sys
from pathlib import Path

GOLD = {
    "D0096": "R0101",  # бензоилхлорид
    "D0082": "R0182",  # гольфы варикозные (80 дтекс >= 67)
    "D0092": "R0335",  # струнодержатель гитары -> позиция 9202
    "D0011": "R0081",  # вино VENETO PDO
    "D0055": "R0257",  # ножной насос -> "ручные или ножные прочие"
    "D0060": "R0168",  # пряжа 100% вискоза для розницы
    "D0118": "R0196",  # зонт с телескопическим стержнем
    "D0078": "R0070",  # ананасы: банка 3 кг, сахар 18,5%
    "D0047": "R0254",  # масляный насос для промсборки
    "D0032": "R0019",  # сурими из минтая
    "D0021": "R0337",  # мундштук кларнета -> позиция 9205 (духовые)
    "D0067": "R0026",  # сливки 48% жира, упаковка 1 кг
}


def main(pred_path: str) -> None:
    ranks: dict[str, int] = {}
    with open(pred_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            did = row["declaration_id"]
            if did in GOLD and row["regulation_id"] == GOLD[did]:
                ranks[did] = int(row["rank"])

    print(f"{'кейс':8s} {'ранг':>4s}")
    for did in GOLD:
        r = ranks.get(did)
        print(f"{did:8s} {r if r is not None else '>10':>4}")

    found = [ranks.get(d, 11) for d in GOLD]  # вне top-10 считаем как 11
    top1 = sum(r == 1 for r in found) / len(GOLD)
    top3 = sum(r <= 3 for r in found) / len(GOLD)
    mrr = sum(1 / r for r in found if r <= 10) / len(GOLD)
    print(f"\nGOLD: top1={top1:.2f}  top3={top3:.2f}  MRR@10={mrr:.3f}")
    print("ориентир из eda.ipynb (раздел 10): top1=0.75  top3=1.00  MRR=0.861")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path("out/predictions.csv")))
