"""
Builds one natural-language document per evolution step: "X evolves into Y
when <condition>". Conditions cover level, items, trade, happiness, time of
day, held items, known moves, location, and the other trigger fields PokeAPI
tracks. Grouped into one JSONL entry per evolution chain so a chain like
Bulbasaur -> Ivysaur -> Venusaur reads as a single connected record.

Output: evolution_docs.jsonl
"""

import json
from collections import defaultdict
from common import load_csv, english_name_map, build_lookup


def condition_phrase(row: dict, trigger_name: str, item_names: dict, move_names: dict,
                      type_names: dict, location_names: dict) -> str:
    parts = []
    trigger = trigger_name.lower()

    if trigger == "level up":
        if row["minimum_level"]:
            parts.append(f"reaching level {row['minimum_level']}")
        else:
            parts.append("leveling up")
    elif trigger == "trade":
        parts.append("trading")
        if row["trade_species_id"]:
            parts.append("for a specific species")
    elif trigger == "use item":
        item = item_names.get(row["trigger_item_id"], "a special item")
        parts.append(f"using a {item}")
    elif trigger == "shed":
        parts.append("leveling up with an open party slot and a spare Poke Ball")
    else:
        parts.append(trigger)

    if row["held_item_id"]:
        parts.append(f"while holding {item_names.get(row['held_item_id'], 'a held item')}")
    if row["time_of_day"]:
        parts.append(f"during the {row['time_of_day']}")
    if row["minimum_happiness"]:
        parts.append(f"with happiness at least {row['minimum_happiness']}")
    if row["minimum_beauty"]:
        parts.append(f"with beauty at least {row['minimum_beauty']}")
    if row["minimum_affection"]:
        parts.append(f"with affection at least {row['minimum_affection']}")
    if row["known_move_id"]:
        parts.append(f"while knowing the move {move_names.get(row['known_move_id'], 'a specific move')}")
    if row["known_move_type_id"]:
        parts.append(f"while knowing a {type_names.get(row['known_move_type_id'], '')}-type move")
    if row["gender_id"] == "1":
        parts.append("if female")
    elif row["gender_id"] == "2":
        parts.append("if male")
    if row["relative_physical_stats"] == "1":
        parts.append("if Attack is higher than Defense")
    elif row["relative_physical_stats"] == "-1":
        parts.append("if Defense is higher than Attack")
    elif row["relative_physical_stats"] == "0":
        parts.append("if Attack equals Defense")
    if row["needs_overworld_rain"] == "1":
        parts.append("while it is raining")
    if row["turn_upside_down"] == "1":
        parts.append("while the device is turned upside down")
    if row["location_id"]:
        parts.append(f"at {location_names.get(row['location_id'], 'a specific location')}")
    if row["minimum_steps"]:
        parts.append(f"after walking {row['minimum_steps']} steps")

    return ", ".join(parts)


def main():
    species = build_lookup(load_csv("pokemon_species.csv"), "id")
    species_names = english_name_map(load_csv("pokemon_species_names.csv"), "pokemon_species_id")
    evolutions = load_csv("pokemon_evolution.csv")
    triggers = english_name_map(load_csv("evolution_trigger_prose.csv"), "evolution_trigger_id")
    item_names = english_name_map(load_csv("item_names.csv"), "item_id")
    move_names = english_name_map(load_csv("move_names.csv"), "move_id")
    type_names = english_name_map(load_csv("type_names.csv"), "type_id")
    location_names = english_name_map(load_csv("location_names.csv"), "location_id")

    # Group evolution steps by chain so each chain becomes one connected document
    chain_steps = defaultdict(list)
    for row in evolutions:
        evolved_id = row["evolved_species_id"]
        sp = species.get(evolved_id, {})
        chain_id = sp.get("evolution_chain_id")
        if chain_id:
            chain_steps[chain_id].append(row)

    docs = []
    for chain_id, steps in chain_steps.items():
        for row in steps:
            evolved_id = row["evolved_species_id"]
            sp = species.get(evolved_id, {})
            from_id = sp.get("evolves_from_species_id")
            evolved_name = species_names.get(evolved_id, "unknown")
            from_name = species_names.get(from_id, "unknown") if from_id else "unknown"
            trigger_name = triggers.get(row["evolution_trigger_id"], "unknown")
            cond = condition_phrase(row, trigger_name, item_names, move_names, type_names, location_names)
            text = f"{from_name} evolves into {evolved_name} by {cond}."
            # Use the row's own id (its real primary key in pokemon_evolution.csv)
            # rather than evolved_species_id -- multiple distinct evolution paths
            # (e.g. regular vs. Alolan Rattata, both evolving into "Raticate" but
            # under different conditions) share the same evolved_species_id, so
            # that alone isn't unique and would silently collide/drop a real fact.
            docs.append({"id": f"evolution-step-{row['id']}", "text": text})

    out_path = "evolution_docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} evolution chain documents to {out_path}")
    print("\nSample records:\n")
    for d in docs[:3]:
        print(d["text"])
        print()


if __name__ == "__main__":
    main()
