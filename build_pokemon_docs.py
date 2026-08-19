"""
Builds one natural-language RAG document per Pokemon from PokeAPI's CSV export.

v2: adds egg groups, growth rate, color, shape, and habitat on top of the
v1 fields (types, base stats, abilities, legendary/mythical flag, flavor text).

Output: pokemon_docs.jsonl
"""

import json
from collections import defaultdict
from common import load_csv, build_lookup, english_name_map, group_by, clean_text


def main():
    pokemon = load_csv("pokemon.csv")
    species = build_lookup(load_csv("pokemon_species.csv"), "id")
    species_en_name = english_name_map(load_csv("pokemon_species_names.csv"), "pokemon_species_id")
    flavor_text = load_csv("pokemon_species_flavor_text.csv")
    types = build_lookup(load_csv("types.csv"), "id")
    pokemon_types = load_csv("pokemon_types.csv")
    stats = build_lookup(load_csv("stats.csv"), "id")
    pokemon_stats = load_csv("pokemon_stats.csv")
    ability_en_name = english_name_map(load_csv("ability_names.csv"), "ability_id")
    pokemon_abilities = load_csv("pokemon_abilities.csv")

    egg_group_names = english_name_map(load_csv("egg_group_prose.csv"), "egg_group_id")
    pokemon_egg_groups = load_csv("pokemon_egg_groups.csv")
    growth_rate_names = english_name_map(load_csv("growth_rate_prose.csv"), "growth_rate_id")
    color_names = english_name_map(load_csv("pokemon_color_names.csv"), "pokemon_color_id")
    shape_names = {
        r["pokemon_shape_id"]: r["name"]
        for r in load_csv("pokemon_shape_prose.csv")
        if r["local_language_id"] == "9"
    }
    habitat_names = english_name_map(load_csv("pokemon_habitat_names.csv"), "pokemon_habitat_id")

    types_by_pokemon = group_by(pokemon_types, "pokemon_id")
    stats_by_pokemon = group_by(pokemon_stats, "pokemon_id")
    abilities_by_pokemon = group_by(pokemon_abilities, "pokemon_id")
    egg_groups_by_species = group_by(pokemon_egg_groups, "species_id")

    flavor_by_species = defaultdict(list)
    for row in flavor_text:
        if row["language_id"] == "9":
            flavor_by_species[row["species_id"]].append(row["flavor_text"])

    docs = []
    for p in pokemon:
        if p["is_default"] != "1":
            continue  # skip cosmetic/variant entries (cosplay, cap, gmax) -- see form_docs.jsonl for those
        pid = p["id"]
        species_id = p["species_id"]
        name = species_en_name.get(species_id, p["identifier"]).strip()
        sp = species.get(species_id, {})

        p_types = sorted(types_by_pokemon.get(pid, []), key=lambda r: r["slot"])
        type_names = [types[t["type_id"]]["identifier"] for t in p_types]
        type_str = "/".join(t.capitalize() for t in type_names)

        stat_parts = []
        for s in sorted(stats_by_pokemon.get(pid, []), key=lambda r: r["stat_id"]):
            stat_info = stats.get(s["stat_id"], {})
            stat_name = stat_info.get("identifier", "unknown").replace("-", " ")
            stat_parts.append(f"{stat_name} {s['base_stat']}")
        stats_str = ", ".join(stat_parts)

        ability_parts = []
        for a in sorted(abilities_by_pokemon.get(pid, []), key=lambda r: r["slot"]):
            aname = ability_en_name.get(a["ability_id"], "unknown")
            ability_parts.append(f"{aname} (hidden ability)" if a["is_hidden"] == "1" else aname)
        abilities_str = ", ".join(ability_parts) if ability_parts else "none listed"

        tags = []
        if sp.get("is_legendary") == "1":
            tags.append("legendary")
        if sp.get("is_mythical") == "1":
            tags.append("mythical")
        tag_str = f" It is classified as {' and '.join(tags)}." if tags else ""

        flavors = flavor_by_species.get(species_id, [])
        flavor = clean_text(flavors[0]) if flavors else ""

        egg_group_ids = [r["egg_group_id"] for r in egg_groups_by_species.get(species_id, [])]
        egg_groups_str = ", ".join(egg_group_names.get(g, "unknown") for g in egg_group_ids)
        growth_rate = growth_rate_names.get(sp.get("growth_rate_id"), "unknown")
        color = color_names.get(sp.get("color_id"), "unknown")
        shape = shape_names.get(sp.get("shape_id"), "unknown")
        habitat = habitat_names.get(sp.get("habitat_id"), "unknown") if sp.get("habitat_id") else None

        text = (
            f"{name} (Pokedex #{species_id}) is a {type_str}-type Pokemon."
            f"{tag_str} "
            f"Base stats: {stats_str}. "
            f"Abilities: {abilities_str}. "
            f"Egg groups: {egg_groups_str or 'none'}. "
            f"Growth rate: {growth_rate}. "
            f"Color: {color}. Body shape: {shape}."
        )
        if habitat:
            text += f" Habitat: {habitat}."
        if flavor:
            text += f" Pokedex entry: {flavor}"

        docs.append({"id": p["identifier"], "text": text.strip()})

    out_path = "pokemon_docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} Pokemon documents to {out_path}")
    print("\nSample record:\n")
    print(docs[0]["text"])


if __name__ == "__main__":
    main()
