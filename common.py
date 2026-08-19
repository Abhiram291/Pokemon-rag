"""Shared helpers for turning PokeAPI CSVs into flat JSONL documents."""

import csv
from pathlib import Path

CSV_DIR = Path(__file__).parent.parent / "pokeapi" / "data" / "v2" / "csv"
EN = "9"  # PokeAPI language_id for English


def load_csv(name: str) -> list[dict]:
    with open(CSV_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_lookup(rows: list[dict], key: str) -> dict:
    return {r[key]: r for r in rows}


def english_name_map(rows: list[dict], id_field: str, name_field: str = "name") -> dict:
    """Rows from a *_names.csv style table -> {id: english_name}."""
    return {r[id_field]: r[name_field] for r in rows if r.get("local_language_id") == EN}


def group_by(rows: list[dict], key: str) -> dict:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r[key], []).append(r)
    return out


def clean_text(s: str) -> str:
    return s.replace("\n", " ").replace("\x0c", " ").replace("\r", " ").strip()
