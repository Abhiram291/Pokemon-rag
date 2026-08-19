"""
Builds one natural-language document per alternate Pokemon form: Mega
Evolutions, regional variants (Alolan/Galarian/Hisuian/Paldean), and other
battle-only or cosmetic forms, with their type if it differs from the base.

Output: form_docs.jsonl
"""

import json
from common import load_csv, build_lookup, english_name_map, group_by

DEFAULT_LANG = "9"


def main():
    forms = load_csv("pokemon_forms.csv")
    form_names = {
        r["pokemon_form_id"]: r
        for r in load_csv("pokemon_form_names.csv")
        if r["local_language_id"] == DEFAULT_LANG
    }
    pokemon = build_lookup(load_csv("pokemon.csv"), "id")
    species_en_name = english_name_map(load_csv("pokemon_species_names.csv"), "pokemon_species_id")
    types = build_lookup(load_csv("types.csv"), "id")
    form_types = group_by(load_csv("pokemon_form_types.csv"), "pokemon_form_id")

    docs = []
    for f in forms:
        # Skip default forms with no alternate name -- those are just the base Pokemon
        if f["is_default"] == "1" and not f["form_identifier"]:
            continue

        fid = f["id"]
        base_pokemon = pokemon.get(f["pokemon_id"], {})
        species_id = base_pokemon.get("species_id")
        base_name = species_en_name.get(species_id, base_pokemon.get("identifier", "unknown"))

        name_row = form_names.get(fid, {})
        form_label = name_row.get("name") or f["form_identifier"].replace("-", " ").title() or "alternate form"

        kind = []
        if f["is_mega"] == "1":
            kind.append("Mega Evolution")
        if f["is_battle_only"] == "1":
            kind.append("battle-only form")
        kind_str = " and ".join(kind) if kind else "alternate form"

        f_types = sorted(form_types.get(fid, []), key=lambda r: r["slot"])
        type_str = ""
        if f_types:
            names = [types[t["type_id"]]["identifier"].capitalize() for t in f_types]
            type_str = f" This form is {'/'.join(names)}-type."

        # Avoid awkward "Mega is a Mega Evolution of Venusaur" -- prefix the base name.
        # Special-case "Mega X"/"Mega Y" -> "Mega Charizard X" (matches official naming).
        if base_name.lower() in form_label.lower():
            display_name = form_label
        elif form_label.strip() in ("Mega X", "Mega Y"):
            display_name = f"Mega {base_name} {form_label.split()[-1]}"
        else:
            display_name = f"{form_label} {base_name}"
        text = f"{display_name} is a {kind_str} of {base_name}.{type_str}"
        docs.append({"id": f"form-{f['identifier']}-{fid}", "text": text})

    out_path = "form_docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} alternate form documents to {out_path}")
    print("\nSample records:\n")
    count = 0
    for d in docs:
        if "mega" in d["text"].lower() or "alola" in d["text"].lower():
            print(d["text"])
            count += 1
        if count >= 4:
            break


if __name__ == "__main__":
    main()
