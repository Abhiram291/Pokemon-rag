"""
Builds natural-language documents describing what changed across Pokemon
generations: Pokemon whose type changed (e.g. Clefairy was Normal before
Fairy existed), stat recalculations (Gen 1's combined "Special" stat splitting
into Sp. Atk/Sp. Def in Gen 2), past abilities, and type effectiveness changes
(e.g. Steel resisting Ghost/Dark before Gen 6).

Output: historical_changes_docs.jsonl
"""

import json
from collections import defaultdict
from common import load_csv, build_lookup, english_name_map


def main():
    pokemon = load_csv("pokemon.csv")
    species_en_name = english_name_map(load_csv("pokemon_species_names.csv"), "pokemon_species_id")
    types = build_lookup(load_csv("types.csv"), "id")
    type_names = english_name_map(load_csv("type_names.csv"), "type_id")
    stats = build_lookup(load_csv("stats.csv"), "id")
    ability_en_name = english_name_map(load_csv("ability_names.csv"), "ability_id")
    generations = build_lookup(load_csv("generations.csv"), "id")

    def gen_label(gen_id: str) -> str:
        g = generations.get(gen_id, {})
        return f"Generation {g.get('identifier', gen_id).replace('generation-', '').upper() if False else g.get('id', gen_id)}"

    def gen_num(gen_id: str) -> str:
        return generations.get(gen_id, {}).get("id", gen_id)

    docs = []

    # --- Type changes (e.g. Clefairy Normal -> Fairy) ---
    types_past = load_csv("pokemon_types_past.csv")
    by_pokemon_gen = defaultdict(list)
    for row in types_past:
        by_pokemon_gen[(row["pokemon_id"], row["generation_id"])].append(row)

    pokemon_lookup = build_lookup(pokemon, "id")
    for (pid, gen_id), rows in by_pokemon_gen.items():
        p = pokemon_lookup.get(pid)
        if not p:
            continue
        name = species_en_name.get(p["species_id"], p["identifier"])
        old_types = "/".join(
            type_names.get(r["type_id"], "unknown") for r in sorted(rows, key=lambda r: r["slot"])
        )
        text = (
            f"{name}'s type has changed across generations. "
            f"Up through Generation {gen_num(gen_id)}, {name} was {old_types}-type. "
            f"Its type was later changed in a subsequent generation (see current Pokemon data for its present type)."
        )
        docs.append({"id": f"history-type-{p['identifier']}-gen{gen_num(gen_id)}", "text": text})

    # --- Type effectiveness changes (e.g. Ghost/Dark vs Steel pre-Gen 6) ---
    efficacy_past = load_csv("type_efficacy_past.csv")
    factor_word = {200: "super effective (2x)", 50: "not very effective (0.5x)", 0: "had no effect (0x)"}
    for row in efficacy_past:
        atk = type_names.get(row["damage_type_id"], "unknown")
        dfn = type_names.get(row["target_type_id"], "unknown")
        factor = int(row["damage_factor"])
        gen_id = row["generation_id"]
        text = (
            f"Type effectiveness has changed: through Generation {gen_num(gen_id)}, "
            f"{atk}-type moves were {factor_word.get(factor, f'{factor}%')} against {dfn}-type Pokemon. "
            f"This was later changed to the current effectiveness value in a subsequent generation."
        )
        docs.append({
            "id": f"history-typechart-{row['damage_type_id']}-{row['target_type_id']}-gen{gen_num(gen_id)}",
            "text": text,
        })

    # --- Stat changes (mainly Gen 1's combined "Special" stat) ---
    stats_past = load_csv("pokemon_stats_past.csv")
    for row in stats_past:
        p = pokemon_lookup.get(row["pokemon_id"])
        if not p:
            continue
        name = species_en_name.get(p["species_id"], p["identifier"])
        stat_name = stats.get(row["stat_id"], {}).get("identifier", "unknown").replace("-", " ")
        gen_id = row["generation_id"]
        text = (
            f"{name}'s {stat_name} stat was {row['base_stat']} as of Generation {gen_num(gen_id)}. "
            f"Note: Generation 1 used a single combined 'Special' stat that later split into "
            f"Special Attack and Special Defense starting in Generation 2."
        )
        docs.append({
            "id": f"history-stat-{p['identifier']}-{row['stat_id']}-gen{gen_num(gen_id)}",
            "text": text,
        })

    # --- Ability changes (real reassignments, not just "no hidden ability yet") ---
    abilities_past = load_csv("pokemon_abilities_past.csv")
    for row in abilities_past:
        if not row["ability_id"]:
            continue  # null = no hidden ability existed yet at this gen, not an interesting fact
        p = pokemon_lookup.get(row["pokemon_id"])
        if not p:
            continue
        name = species_en_name.get(p["species_id"], p["identifier"])
        ability = ability_en_name.get(row["ability_id"], "unknown")
        gen_id = row["generation_id"]
        slot_desc = "hidden ability" if row["is_hidden"] == "1" else "ability"
        text = (
            f"As of Generation {gen_num(gen_id)}, {name} had {ability} as its {slot_desc}. "
            f"This was later changed to its current ability."
        )
        docs.append({
            "id": f"history-ability-{p['identifier']}-gen{gen_num(gen_id)}",
            "text": text,
        })

    out_path = "historical_changes_docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} historical change documents to {out_path}")
    print("\nSample records:\n")
    for d in docs:
        if "clefairy" in d["id"] or "steel" in d["text"].lower() and "ghost" in d["text"].lower():
            print(d["text"])
            print()


if __name__ == "__main__":
    main()
