"""Стадия 1: гибридный ретривер = char-TF-IDF + BM25 (леммы) + dense (USER-bge-m3).

Итоговый скор - сумма min-max-нормированных скоров трёх методов (bake-off в
eda.ipynb, раздел 8: эта комбинация лучше каждого метода по отдельности и
лучше RRF).
"""
import re

import numpy as np

from . import config


def minmax(S: np.ndarray) -> np.ndarray:
    lo = S.min(axis=1, keepdims=True)
    hi = S.max(axis=1, keepdims=True)
    return (S - lo) / (hi - lo + 1e-9)


def char_tfidf_scores(docs: list[str], queries: list[str]) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=config.CHAR_NGRAM_RANGE,
        min_df=config.CHAR_MIN_DF,
        sublinear_tf=True,
    )
    D = vec.fit_transform(docs)
    Q = vec.transform(queries)
    return linear_kernel(Q, D)


def bm25_scores(docs: list[str], queries: list[str]) -> np.ndarray:
    import pymorphy3
    from rank_bm25 import BM25Okapi

    morph = pymorphy3.MorphAnalyzer()
    cache: dict[str, str] = {}

    def lemmas(text: str) -> list[str]:
        toks = re.findall(r"[а-яa-z0-9]+", text)
        return [cache.setdefault(t, morph.parse(t)[0].normal_form) for t in toks]

    bm25 = BM25Okapi([lemmas(d) for d in docs])
    return np.vstack([bm25.get_scores(lemmas(q)) for q in queries])


def dense_scores(docs_cased: list[str], queries: list[str], device: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.DENSE_MODEL, device=device)
    E_d = model.encode(
        docs_cased,
        batch_size=config.DENSE_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    E_q = model.encode(
        queries,
        batch_size=config.DENSE_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return E_q @ E_d.T


def hybrid_scores(S_char: np.ndarray, S_bm25: np.ndarray, S_dense: np.ndarray) -> np.ndarray:
    return minmax(S_char) + minmax(S_bm25) + minmax(S_dense)


def top1_margins(S: np.ndarray) -> np.ndarray:
    srt = np.sort(S, axis=1)[:, ::-1]
    return srt[:, 0] - srt[:, 1]
