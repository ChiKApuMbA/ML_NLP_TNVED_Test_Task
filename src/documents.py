"""Тексты для матчинга: обогащённые документы регуляций и запросы деклараций.

Документ регуляции = уровни пути по иерархии + глосса листа + description +
explanation, с дедупликацией повторяющихся кусков
"""
import re


def norm(s: str | None) -> str:
    return (s or "").lower().replace("ё", "е")


def _doc_parts(reg: dict, hier: dict[str, dict]) -> list[str]:
    parts: list[str] = []
    h = hier.get(reg["code"])
    if h:
        for lvl in h["path"]:
            t = re.sub(r"\[.+?\]\s*$", "", lvl)  # глоссу добавляем отдельно
            t = t.lstrip("– ").strip().rstrip(":")
            if t:
                parts.append(t)
        if h["gloss"]:
            parts.append(h["gloss"])
    parts += [reg["description"], reg["explanation"]]
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        key = norm(p)[:80]
        if key and key not in seen:
            seen.add(key)
            out.append(p)
    return out


def build_document(reg: dict, hier: dict[str, dict], lower: bool = True) -> str:
    """lower=True — для лексических методов; lower=False — исходный регистр для эмбеддингов."""
    text = " . ".join(_doc_parts(reg, hier))
    return norm(text) if lower else text


def build_query(decl: dict) -> str:
    return norm(f"{decl['G31_1']} ; {decl['desc_extention']}")
