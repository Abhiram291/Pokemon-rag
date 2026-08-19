"""Loads and renders the versioned prompt templates in prompts/."""

import yaml
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent / "prompts"


def load_prompt(name: str) -> dict:
    path = PROMPTS_DIR / f"{name}.yaml"
    return yaml.safe_load(path.read_text())


def render(name: str, **kwargs) -> str:
    p = load_prompt(name)
    return p["template"].format(**kwargs)
