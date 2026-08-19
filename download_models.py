"""Разовая предзагрузка моделей в локальный кэш HF.

Запуск:
    python download_models.py
"""
from huggingface_hub import hf_hub_download, list_repo_files

from src import config


def main() -> None:
    # 1) dense-энкодер ретривера - качаем через sentence-transformers,
    #    чтобы в кэше оказались ровно нужные для инференса файлы
    from sentence_transformers import SentenceTransformer

    print(f"качаем {config.DENSE_MODEL}...")
    SentenceTransformer(config.DENSE_MODEL, device="cpu")
    print("ok")

    # 2) GGUF для LLM-реранка
    print(f"качаем {config.LLM_REPO} ({config.LLM_QUANT})...")
    files = sorted(
        f for f in list_repo_files(config.LLM_REPO)
        if config.LLM_QUANT in f.lower() and f.endswith(".gguf")
    )
    assert files, f"в {config.LLM_REPO} нет файлов кванта {config.LLM_QUANT}"
    for f in files:
        print(" ", hf_hub_download(config.LLM_REPO, f))
    print("ok")


if __name__ == "__main__":
    main()
