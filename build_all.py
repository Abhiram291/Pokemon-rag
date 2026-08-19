"""
Runs all 10 document-builder scripts in sequence, in the correct directory
so their relative paths (../pokeapi/data/v2/csv via common.py) resolve.

Run this after cloning/pulling the PokeAPI CSVs and before building the
index. Safe to re-run any time -- each script fully regenerates its JSONL
output rather than appending.

Usage: python build_all.py
"""

import subprocess
import sys
from pathlib import Path

BUILD_SCRIPTS = [
    "build_pokemon_docs.py",
    "build_move_docs.py",
    "build_item_docs.py",
    "build_type_efficacy_docs.py",
    "build_evolution_docs.py",
    "build_nature_docs.py",
    "build_form_docs.py",
    "build_learnset_docs.py",
    "build_held_item_docs.py",
    "build_historical_changes_docs.py",
]


def main():
    here = Path(__file__).parent
    csv_dir = here.parent / "pokeapi" / "data" / "v2" / "csv"
    if not csv_dir.exists():
        print(f"ERROR: expected PokeAPI CSVs at {csv_dir}")
        print("Clone them first:")
        print("  git clone --depth 1 --filter=blob:none --sparse "
              "https://github.com/PokeAPI/pokeapi.git")
        print("  cd pokeapi && git sparse-checkout set data/v2/csv")
        sys.exit(1)

    total_docs = 0
    for script in BUILD_SCRIPTS:
        print(f"\n=== Running {script} ===")
        result = subprocess.run(
            [sys.executable, script], cwd=here, capture_output=True, text=True
        )
        print(result.stdout.strip())
        if result.returncode != 0:
            print(f"FAILED: {script}")
            print(result.stderr)
            sys.exit(1)
        # Pull the doc count out of the script's own "Wrote N ... documents" line
        for line in result.stdout.splitlines():
            if line.startswith("Wrote"):
                try:
                    total_docs += int(line.split()[1])
                except (IndexError, ValueError):
                    pass

    print(f"\n=== Done. {total_docs} total documents across {len(BUILD_SCRIPTS)} JSONL files. ===")


if __name__ == "__main__":
    main()
