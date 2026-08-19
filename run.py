"""Ранжирование регуляций ТН ВЭД по тексту таможенной декларации.

Запуск (модели должны быть предзагружены скриптом download_models.py):

    python run.py --data ./data --out ./out

Пайплайн: гибридный ретривер (char-TF-IDF + BM25 + USER-bge-m3) -> точечный
листвайз LLM-реранк (Qwen2.5-7B-Instruct) неуверенных деклараций -> top-10 +
строгая валидация формата. Дизайн-решения и их проверка - в eda.ipynb.
"""
import argparse
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

from src import config, retrieval
from src.data_io import load_declarations, load_regulations, resolve_data_dir, write_predictions
from src.documents import build_document, build_query
from src.knowledge import parse_hierarchy, parse_position_titles
from src.validate import validate_predictions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data", help="каталог с входными файлами")
    ap.add_argument("--out", default="./out", help="каталог для predictions.csv")
    ap.add_argument("--skip-llm", action="store_true",
                    help="только ретривер, без LLM-реранка (деградация Hit@1, формат корректен)")
    ap.add_argument("--llm-path", default=None, help="путь к GGUF (по умолчанию - из кэша HF)")
    args = ap.parse_args()

    t0 = time.time()

    def stage(msg: str) -> None:
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    data_dir = resolve_data_dir(args.data)
    stage(f"данные: {data_dir.resolve()}")
    decls = load_declarations(data_dir)
    regs = load_regulations(data_dir)
    hier = parse_hierarchy(data_dir / "tnved_knowledge.txt")
    pos_title = parse_position_titles(data_dir / "tnved_knowledge.txt")
    covered = sum(r["code"] in hier for r in regs)
    stage(f"загружено: {len(decls)} деклараций, {len(regs)} регуляций; "
          f"иерархия покрывает {covered}/{len(regs)} кодов")

    docs_lower = [build_document(r, hier, lower=True) for r in regs]
    docs_cased = [build_document(r, hier, lower=False) for r in regs]
    queries = [build_query(d) for d in decls]

    stage("ретривер: char-TF-IDF...")
    S_char = retrieval.char_tfidf_scores(docs_lower, queries)
    stage("ретривер: BM25 (леммы)...")
    S_bm25 = retrieval.bm25_scores(docs_lower, queries)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stage(f"ретривер: dense ({config.DENSE_MODEL}, device={device})...")
    S_dense = retrieval.dense_scores(docs_cased, queries, device)

    S = retrieval.hybrid_scores(S_char, S_bm25, S_dense)
    margins = retrieval.top1_margins(S)
    uncertain = np.where(margins < config.MARGIN_THRESHOLD)[0]
    stage(f"гибрид готов; неуверенных (margin < {config.MARGIN_THRESHOLD}): "
          f"{len(uncertain)} из {len(decls)}")

    if args.skip_llm:
        stage("LLM-реранк пропущен (--skip-llm)")
    else:
        from src.rerank_llm import rerank, resolve_llm_path
        llm_path = args.llm_path or resolve_llm_path()
        stage(f"LLM-реранк: {llm_path}")
        S = rerank(S, decls, regs, hier, pos_title, uncertain, llm_path, log=stage)

    stage("формирование top-10 и запись...")
    rows = []
    for qi, d in enumerate(decls):
        order = np.argsort(-S[qi])[: config.TOP_N_OUT]
        for rank, j in enumerate(order, 1):
            rows.append({
                "declaration_id": d["declaration_id"],
                "rank": rank,
                "regulation_id": regs[j]["regulation_id"],
                "score": f"{S[qi, j]:.6f}",
            })

    out_path = resolve_out_path(args.out)
    write_predictions(out_path, rows)
    validate_predictions(
        out_path,
        declaration_ids={d["declaration_id"] for d in decls},
        regulation_ids={r["regulation_id"] for r in regs},
        top_n=config.TOP_N_OUT,
    )
    stage(f"готово: {out_path}")


def resolve_out_path(out_arg: str):
    from pathlib import Path

    return Path(out_arg) / "predictions.csv"


if __name__ == "__main__":
    main()
