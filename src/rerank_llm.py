"""Стадия 2: точечный листвайз LLM-реранк неуверенных деклараций.

Декларации с малым отрывом top1-top2 у ретривера получают второй проход:
LLM (Qwen2.5-7B-Instruct GGUF через llama.cpp) видит top-K кандидатов одним
промптом и выбирает лучший; выбранный поднимается на 1-е место, остальной
порядок ретривера сохраняется. Непарсибельный ответ => порядок не меняется.

Валидировано в eda.ipynb, раздел 10: GOLD top1 0.67->0.75, top3 0.83->1.00.
"""
import re
from pathlib import Path

import numpy as np

from . import config

LETTERS = "ABCDEFGHIJKLMNOPQRST"[: config.K_CANDIDATES]
POS_REF_RE = re.compile(r"(позици\w*\s+)(\d{4})")

SYSTEM = (
    "Ты — эксперт по классификации товаров в ТН ВЭД ЕАЭС. "
    "Тебе дают описание товара из таможенной декларации и варианты регуляций."
)


def resolve_llm_path() -> str:
    """Путь к GGUF в локальном HF-кэше (докачан заранее скриптом download_models.py).

    Работает офлайн: local_files_only=True. При сплите на части возвращаем
    первую — llama.cpp подхватывает остальные сам.
    """
    from huggingface_hub import snapshot_download

    snap = snapshot_download(
        config.LLM_REPO,
        allow_patterns=[f"*{config.LLM_QUANT}*"],
        local_files_only=True,
    )
    files = sorted(Path(snap).glob(f"*{config.LLM_QUANT}*.gguf"))
    if not files:
        raise FileNotFoundError(
            f"GGUF {config.LLM_QUANT} не найден в кэше HF — запустите download_models.py"
        )
    return str(files[0])


def _resolve_positions(text: str, pos_title: dict[str, str]) -> str:
    """'товарной позиции 9205' -> 'товарной позиции 9205 (Инструменты музыкальные духовые ...)'."""
    def rep(m: re.Match) -> str:
        title = pos_title.get(m.group(2))
        return m.group(0) + (f" ({title[:70]})" if title else "")

    return POS_REF_RE.sub(rep, text)


def candidate_text(reg: dict, hier: dict[str, dict], pos_title: dict[str, str]) -> str:
    h = hier.get(reg["code"], {})
    branch = " > ".join(
        t.lstrip("– ").strip().rstrip(":")
        for t in h.get("path", [])[-3:-1]
        if t.strip("– :")
    )
    s = _resolve_positions(reg["description"][:260], pos_title)
    if reg["explanation"]:
        s += ". Уточнение: " + _resolve_positions(reg["explanation"][:120], pos_title)
    if branch:
        s += ". Ветка: " + branch
    return s


def build_messages(decl: dict, cand_regs: list[dict], hier: dict, pos_title: dict) -> list[dict]:
    lines = "\n".join(
        f"{LETTERS[i]}) {candidate_text(r, hier, pos_title)}" for i, r in enumerate(cand_regs)
    )
    user = (
        f"ТОВАР: {decl['G31_1']}. {decl['desc_extention']}\n\n"
        f"ВАРИАНТЫ РЕГУЛЯЦИЙ:\n{lines}\n\n"
        "Выбери РОВНО ОДИН вариант, точнее всего соответствующий товару. Правила:\n"
        "1. Сверяй КАЖДЫЙ числовой порог варианта («менее X», «X или более», «не более X») "
        "с конкретным значением из описания товара.\n"
        "2. Учитывай отрицания («не …», «кроме»), материал, назначение, "
        "новый/бывший в употреблении, розница/опт.\n"
        "3. Если товар удовлетворяет всем условиям специфичного варианта, выбирай его; "
        "вариант со словом «прочие» выбирай только если ни один специфичный не подходит.\n"
        f"Ответь только одной буквой (A-{LETTERS[-1]}), без пояснений."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def rerank(
    S_retr: np.ndarray,
    decls: list[dict],
    regs: list[dict],
    hier: dict,
    pos_title: dict,
    uncertain_idx: np.ndarray,
    llm_path: str,
    log=print,
) -> np.ndarray:
    """Возвращает новую матрицу скоров: выбор LLM поднят выше максимума строки."""
    from llama_cpp import Llama

    import os

    llm = Llama(
        model_path=llm_path,
        n_ctx=config.LLM_N_CTX,
        n_threads=os.cpu_count(),
        n_gpu_layers=-1,  # CUDA-сборка: все слои на GPU; CPU-сборка игнорирует
        seed=config.LLM_SEED,
        verbose=False,
    )

    cand = np.argsort(-S_retr, axis=1)[:, : config.K_CANDIDATES]
    S_out = S_retr.copy()
    changed = 0
    for n, qi in enumerate(uncertain_idx, 1):
        decl = decls[qi]
        cand_regs = [regs[j] for j in cand[qi]]
        out = llm.create_chat_completion(
            build_messages(decl, cand_regs, hier, pos_title),
            temperature=0,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        ans = out["choices"][0]["message"]["content"].strip().upper()
        if ans and ans[0] in LETTERS:
            ci = LETTERS.index(ans[0])
            j = cand[qi][ci]
            if j != np.argmax(S_retr[qi]):
                changed += 1
            S_out[qi, j] = S_retr[qi].max() + 1.0
        if n % 10 == 0 or n == len(uncertain_idx):
            log(f"  LLM-реранк: {n}/{len(uncertain_idx)}")
    log(f"  LLM сменил top-1 у {changed} из {len(uncertain_idx)} деклараций")
    return S_out
