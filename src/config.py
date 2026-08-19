"""Все зафиксированные параметры пайплайна (выбраны в eda.ipynb, разделы 5-10)."""

# --- ретривер (стадия 1) ---
CHAR_NGRAM_RANGE = (3, 5)
CHAR_MIN_DF = 2
DENSE_MODEL = "deepvk/USER-bge-m3"
DENSE_BATCH_SIZE = 32

# --- LLM-реранк (стадия 2) ---
LLM_REPO = "Qwen/Qwen2.5-7B-Instruct-GGUF"
LLM_QUANT = "q6_k"
MARGIN_THRESHOLD = 0.35
K_CANDIDATES = 10
LLM_N_CTX = 4096
LLM_MAX_TOKENS = 4
LLM_SEED = 0

# --- вывод ---
TOP_N_OUT = 10
