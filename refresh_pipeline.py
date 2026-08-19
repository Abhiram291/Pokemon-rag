"""
Refresh pipeline: keeps the JSONL knowledge base in sync with PokeAPI's
source CSVs, without blindly re-running all 10 builder scripts every time.

WHAT THIS SOLVES: right now the JSONL files in this folder are a frozen
snapshot from whenever build_all.py last ran. If PokeAPI adds a new game,
new Pokemon, or fixes a stat somewhere, nothing here knows about it until
someone manually re-runs the builders. This script automates that -- and
does it CHEAPLY, by only re-running the builders whose source CSVs
actually changed, instead of re-processing all 184 CSVs every time.

HOW IT DECIDES WHAT CHANGED: each CSV's content is hashed (SHA-256) and
compared against a manifest saved from the last successful refresh
(csv_manifest.json). If a CSV's hash is the same as last time, it didn't
change -- skip it. This is more reliable than checking file modification
times, which can change without content changing (e.g. a fresh git clone
touches every file's mtime regardless of what's actually different).

WHAT GETS REPORTED: for every builder that DID re-run, this diffs its new
JSONL output against the previous version BY ID (added / removed /
modified documents) -- so you see exactly what changed in the knowledge
base, not just "10 files were touched."

WHAT THIS DOESN'T DO YET (documented, not hidden): it does not push
changed documents into the Chroma vector store incrementally -- that
already happens for free every time retriever.py starts up (it upserts
the full corpus on load), just not in a way that skips unchanged
documents' embeddings. Making that step skip-unchanged too is a real
follow-on optimization, not required for correctness.

Usage:
  python refresh_pipeline.py            # download latest CSVs, refresh what changed
  python refresh_pipeline.py --dry-run  # show what WOULD change, don't rebuild anything
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
CSV_DIR = HERE.parent / "pokeapi" / "data" / "v2" / "csv"
MANIFEST_PATH = HERE / "refresh" / "csv_manifest.json"
BACKUP_DIR = HERE / "refresh" / "previous_jsonl"

# Maps each builder script to the CSV files it actually reads. If none of a
# builder's listed CSVs changed, that builder is skipped entirely. Derived
# directly from each build_*.py's own load_csv() calls.
BUILDER_DEPENDENCIES = {
    "build_pokemon_docs.py": [
        "pokemon.csv", "pokemon_species.csv", "pokemon_species_names.csv",
        "pokemon_species_flavor_text.csv", "types.csv", "type_names.csv",
        "pokemon_types.csv", "stats.csv", "pokemon_stats.csv",
        "ability_names.csv", "pokemon_abilities.csv", "egg_group_prose.csv",
        "pokemon_egg_groups.csv", "growth_rate_prose.csv",
        "pokemon_color_names.csv", "pokemon_shape_prose.csv",
        "pokemon_habitat_names.csv", "type_efficacy.csv",
    ],
    "build_move_docs.py": [
        "moves.csv", "move_names.csv", "type_names.csv",
        "move_damage_class_prose.csv", "move_effect_prose.csv",
        "move_target_prose.csv", "move_meta.csv", "move_meta_ailment_names.csv",
    ],
    "build_item_docs.py": [
        "items.csv", "item_names.csv", "item_category_prose.csv",
        "item_categories.csv", "item_prose.csv", "item_fling_effect_prose.csv",
        "item_flavor_text.csv",
    ],
    "build_type_efficacy_docs.py": ["types.csv", "type_names.csv", "type_efficacy.csv"],
    "build_evolution_docs.py": [
        "pokemon_species.csv", "pokemon_species_names.csv",
        "pokemon_evolution.csv", "evolution_trigger_prose.csv",
        "item_names.csv", "move_names.csv", "type_names.csv", "location_names.csv",
    ],
    "build_nature_docs.py": ["natures.csv", "nature_names.csv", "stats.csv", "contest_type_names.csv"],
    "build_form_docs.py": [
        "pokemon_forms.csv", "pokemon_form_names.csv", "pokemon.csv",
        "pokemon_species_names.csv", "types.csv", "pokemon_form_types.csv",
    ],
    "build_learnset_docs.py": [
        "pokemon.csv", "pokemon_species_names.csv", "move_names.csv",
        "pokemon_moves.csv", "pokemon_move_method_prose.csv",
        "machines.csv", "item_names.csv", "version_groups.csv",
    ],
    "build_held_item_docs.py": [
        "pokemon.csv", "pokemon_species_names.csv", "item_names.csv",
        "pokemon_items.csv", "versions.csv", "version_names.csv",
    ],
    "build_historical_changes_docs.py": [
        "pokemon.csv", "pokemon_species_names.csv", "types.csv", "type_names.csv",
        "stats.csv", "ability_names.csv", "generations.csv",
        "pokemon_types_past.csv", "type_efficacy_past.csv",
        "pokemon_stats_past.csv", "pokemon_abilities_past.csv",
    ],
}

# Which JSONL file each builder produces, for the before/after diff step.
BUILDER_OUTPUT = {
    "build_pokemon_docs.py": "pokemon_docs.jsonl",
    "build_move_docs.py": "move_docs.jsonl",
    "build_item_docs.py": "item_docs.jsonl",
    "build_type_efficacy_docs.py": "type_efficacy_docs.jsonl",
    "build_evolution_docs.py": "evolution_docs.jsonl",
    "build_nature_docs.py": "nature_docs.jsonl",
    "build_form_docs.py": "form_docs.jsonl",
    "build_learnset_docs.py": "learnset_docs.jsonl",
    "build_held_item_docs.py": "held_item_docs.jsonl",
    "build_historical_changes_docs.py": "historical_changes_docs.jsonl",
}


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


def detect_changed_csvs(manifest: dict) -> set[str]:
    """Compares every CSV's current hash against the manifest. A CSV with
    no prior entry (first-ever run) counts as changed too."""
    changed = set()
    for csv_path in CSV_DIR.glob("*.csv"):
        current_hash = hash_file(csv_path)
        if manifest.get(csv_path.name) != current_hash:
            changed.add(csv_path.name)
    return changed


def builders_to_rerun(changed_csvs: set[str]) -> list[str]:
    return [
        builder for builder, deps in BUILDER_DEPENDENCIES.items()
        if changed_csvs & set(deps)
    ]


def load_ids(jsonl_path: Path) -> dict[str, str]:
    """Returns {id: text} for a JSONL file, or {} if it doesn't exist yet."""
    if not jsonl_path.exists():
        return {}
    out = {}
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                out[row["id"]] = row["text"]
    return out


def diff_jsonl(before: dict[str, str], after: dict[str, str]) -> dict:
    before_ids, after_ids = set(before), set(after)
    added = after_ids - before_ids
    removed = before_ids - after_ids
    modified = {i for i in (before_ids & after_ids) if before[i] != after[i]}
    return {"added": len(added), "removed": len(removed), "modified": len(modified)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                         help="Show what would change without rebuilding anything.")
    parser.add_argument("--skip-download", action="store_true",
                         help="Use the CSVs already on disk instead of re-downloading -- "
                              "useful for testing the diff/rerun logic itself.")
    args = parser.parse_args()

    if not args.skip_download:
        print("Downloading latest PokeAPI CSVs...")
        result = subprocess.run(
            [sys.executable, str(HERE / "download_pokeapi_csvs.py")],
            cwd=HERE, capture_output=True, text=True,
        )
        print(result.stdout.strip())
        if result.returncode != 0:
            print("FAILED to download CSVs:", result.stderr)
            sys.exit(1)
    else:
        print("Skipping download, using CSVs already on disk.")

    manifest = load_manifest()
    changed_csvs = detect_changed_csvs(manifest)

    if not changed_csvs:
        print("\nNo CSV changes detected. Knowledge base is already up to date.")
        return

    print(f"\n{len(changed_csvs)} CSV file(s) changed:")
    for csv in sorted(changed_csvs):
        print(f"  {csv}")

    to_rerun = builders_to_rerun(changed_csvs)
    print(f"\n{len(to_rerun)} of 10 builder(s) affected: {to_rerun if to_rerun else '(none)'}")

    if args.dry_run:
        print("\n--dry-run: stopping here, nothing was rebuilt.")
        return

    if not to_rerun:
        # CSVs changed but none of our tracked dependencies -- still update
        # the manifest so we don't re-flag these same changes next time.
        new_manifest = {p.name: hash_file(p) for p in CSV_DIR.glob("*.csv")}
        save_manifest(new_manifest)
        return

    # Snapshot current JSONL state (before) for the diff, then rebuild.
    before_state = {}
    for builder in to_rerun:
        out_file = HERE / BUILDER_OUTPUT[builder]
        before_state[builder] = load_ids(out_file)

    print()
    for builder in to_rerun:
        print(f"=== Running {builder} ===")
        result = subprocess.run([sys.executable, builder], cwd=HERE, capture_output=True, text=True)
        print(result.stdout.strip())
        if result.returncode != 0:
            print(f"FAILED: {builder}")
            print(result.stderr)
            sys.exit(1)

    print("\n=== Changes to the knowledge base ===")
    for builder in to_rerun:
        out_file = HERE / BUILDER_OUTPUT[builder]
        after_state = load_ids(out_file)
        diff = diff_jsonl(before_state[builder], after_state)
        print(f"  {BUILDER_OUTPUT[builder]}: "
              f"+{diff['added']} added, -{diff['removed']} removed, "
              f"~{diff['modified']} modified")

    new_manifest = {p.name: hash_file(p) for p in CSV_DIR.glob("*.csv")}
    save_manifest(new_manifest)
    print(f"\nManifest updated. Next run will only re-check for further changes.")
    print("Note: restart ask.py / re-run any long-lived retriever process to "
          "pick up the updated JSONL files -- the vector store re-upserts "
          "from the JSONL files fresh on every startup.")


if __name__ == "__main__":
    main()
