"""
Builds one natural-language document per Pokemon listing which items it can
be found holding when encountered in the wild, and roughly how common each
is (rarity is a percentage chance).

Output: held_item_docs.jsonl
"""

import json
from collections import defaultdict
from common import load_csv, english_name_map, group_by

DEFAULT_LANG = "9"


def main():
    pokemon = load_csv("pokemon.csv")
    species_en_name = english_name_map(load_csv("pokemon_species_names.csv"), "pokemon_species_id")
    item_names = english_name_map(load_csv("item_names.csv"), "item_id")
    pokemon_items = load_csv("pokemon_items.csv")
    versions = load_csv("versions.csv")
    version_name = english_name_map(load_csv("version_names.csv"), "version_id")

    items_by_pokemon = group_by(pokemon_items, "pokemon_id")

    docs = []
    for p in pokemon:
        if p["is_default"] != "1":
            continue  # skip cosmetic/variant entries -- avoids near-duplicate held-item lists
        pid = p["id"]
        species_id = p["species_id"]
        name = species_en_name.get(species_id, p["identifier"])

        rows = items_by_pokemon.get(pid, [])
        if not rows:
            continue

        # Collapse across game versions: same item can appear in many
        # versions at the same rarity -- just report the item + rarity once.
        seen = {}
        for r in rows:
            item = item_names.get(r["item_id"], "unknown item")
            rarity = r["rarity"]
            key = item
            if key not in seen or int(rarity) > int(seen[key]):
                seen[key] = rarity

        item_strs = [f"{item} ({rarity}% chance)" for item, rarity in seen.items()]
        text = f"In the wild, {name} can be found holding: {', '.join(item_strs)}."
        docs.append({"id": f"held-items-{p['identifier']}", "text": text})

    out_path = "held_item_docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} held-item documents to {out_path}")
    print("\nSample records:\n")
    for target in ("bulbasaur", "zubat", "pikachu"):
        for d in docs:
            if d["id"] == f"held-items-{target}":
                print(d["text"])
        else:
            continue
    if not any(d["id"] == "held-items-bulbasaur" for d in docs):
        print("(Bulbasaur has no recorded wild held items in this dataset -- expected, it's starter-only)")


if __name__ == "__main__":
    main()
