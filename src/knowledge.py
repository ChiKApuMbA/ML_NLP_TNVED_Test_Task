"""Парсинг tnved_knowledge.txt: дерево ТН ВЭД и названия товарных позиций.

Файл состоит из повторяющихся по разделам блоков: `ИЕРАРХИЯ ТН ВЭД`,
`ПРИМЕЧАНИЯ`, `ПОЯСНЕНИЯ`. Нам нужны только блоки иерархии: строки вида
`<код> | <текст>`, уровень вложенности задан отступом.
"""
import re
from pathlib import Path

LINE_RE = re.compile(r"^(\s*)([0-9]{2,10})?\s*\|\s*(.*)$")
_BLOCK_BREAKERS = ("ПРИМЕЧАНИЯ", "ПОЯСНЕНИЯ", "РАЗДЕЛ ")


def _hierarchy_lines(path: Path):
    in_hier = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\n")
            if s.startswith("ИЕРАРХИЯ ТН ВЭД"):
                in_hier = True
                continue
            if s.startswith(_BLOCK_BREAKERS):
                in_hier = False
                continue
            if in_hier and "|" in s:
                m = LINE_RE.match(s)
                if m:
                    yield len(m.group(1)), m.group(2), m.group(3).strip()


def parse_hierarchy(path: Path) -> dict[str, dict]:
    """code(10) -> {'path': [тексты уровней от раздела до листа], 'gloss': расшифровка из []}."""
    nodes: dict[str, dict] = {}
    stack: list[tuple[int, str]] = []  # (indent, text)
    for indent, code, text in _hierarchy_lines(path):
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, text))
        if code and len(code) == 10:
            gloss_m = re.search(r"\[(.+?)\]\s*$", text)
            nodes[code] = {
                "path": [t for _, t in stack],
                "gloss": gloss_m.group(1) if gloss_m else None,
            }
    return nodes


def parse_position_titles(path: Path) -> dict[str, str]:
    """code(4) -> название товарной позиции (для резолва ссылок 'позиции XXXX' в промпте LLM)."""
    titles: dict[str, str] = {}
    for _, code, text in _hierarchy_lines(path):
        if code and len(code) == 4:
            titles[code] = text.rstrip(":")
    return titles
