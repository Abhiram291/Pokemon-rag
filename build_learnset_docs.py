"""
Builds one natural-language learnset document per Pokemon: which moves it
learns by leveling up (with levels), which TMs/HMs teach it moves, which
moves it can learn via breeding (egg moves), and via move tutors.

pokemon_moves.csv has ~640k rows because it repeats every learnset for every
game version a Pokemon appeared in. We only want the CURRENT picture, so for
each Pokemon we take only the rows from the most recent version_group it
appears in -- this avoids both duplication and outdated generation-specific
movesets.

Output: learnset_docs.jsonl
"""

import json
from collections import defaultdict
from common import load_csv, build_lookup, english_name_map, group_by


def main():
    pokemon = load_csv("pokemon.csv")
    species_en_name = english_name_map(load_csv("pokemon_species_names.csv"), "pokemon_species_id")
    move_names = english_name_map(load_csv("move_names.csv"), "move_id")

    pokemon_moves = load_csv("pokemon_moves.csv")
    methods = english_name_map(load_csv("pokemon_move_method_prose.csv"), "pokemon_move_method_id")

    # version_group_id -> chronological order (id is NOT chronological -- old
    # Japan-only version groups and a few side-game entries have high ids)
    vg_order = {r["id"]: int(r["order"]) for r in load_csv("version_groups.csv")}

    # TM/HM number lookup: (version_group_id, move_id) -> machine_number
    machines = load_csv("machines.csv")
    machine_by_vg_move = {(m["version_group_id"], m["move_id"]): m["machine_number"] for m in machines}
    item_names = english_name_map(load_csv("item_names.csv"), "item_id")
    machine_item = {(m["version_group_id"], m["move_id"]): m["item_id"] for m in machines}

    # For each Pokemon, pick the most chronologically recent version_group
    # that actually has level-up moves recorded (method_id "1") -- this
    # excludes side-game version groups that only log oddball move methods.
    best_order_for_pokemon = defaultdict(lambda: -1)
    best_vg_for_pokemon = {}
    for row in pokemon_moves:
        if row["pokemon_move_method_id"] != "1":
            continue
        pid = row["pokemon_id"]
        vg = row["version_group_id"]
        order = vg_order.get(vg, -1)
        if order > best_order_for_pokemon[pid]:
            best_order_for_pokemon[pid] = order
            best_vg_for_pokemon[pid] = vg

    moves_by_pokemon = group_by(pokemon_moves, "pokemon_id")

    docs = []
    for p in pokemon:
        if p["is_default"] != "1":
            continue  # skip cosmetic/variant entries -- avoids near-duplicate learnsets
        pid = p["id"]
        species_id = p["species_id"]
        name = species_en_name.get(species_id, p["identifier"])

        all_rows = moves_by_pokemon.get(pid, [])
        current_vg = best_vg_for_pokemon.get(pid)
        if current_vg is None:
            continue
        current_rows = [r for r in all_rows if r["version_group_id"] == current_vg]
        if not current_rows:
            continue

        by_method = defaultdict(list)
        for r in current_rows:
            by_method[r["pokemon_move_method_id"]].append(r)

        parts = [f"{name}'s current learnset:"]

        # Level-up moves, sorted by level
        level_rows = by_method.get("1", [])
        if level_rows:
            level_moves = sorted(
                {(int(r["level"]), move_names.get(r["move_id"], "unknown")) for r in level_rows}
            )
            level_str = "; ".join(
                f"level {lvl}: {mv}" if lvl > 0 else f"{mv} (known from start)"
                for lvl, mv in level_moves
            )
            parts.append(f"Level-up moves: {level_str}.")

        # TM/HM (machine) moves
        machine_rows = by_method.get("4", [])
        if machine_rows:
            tm_moves = set()
            for r in machine_rows:
                mv = move_names.get(r["move_id"], "unknown")
                key = (r["version_group_id"], r["move_id"])
                num = machine_by_vg_move.get(key)
                item_id = machine_item.get(key)
                tm_label = item_names.get(item_id, f"TM{num}" if num else "TM")
                tm_moves.add(f"{mv} ({tm_label})")
            parts.append(f"TM/HM-compatible moves: {', '.join(sorted(tm_moves))}.")

        # Egg moves
        egg_rows = by_method.get("2", [])
        if egg_rows:
            egg_moves = sorted({move_names.get(r["move_id"], "unknown") for r in egg_rows})
            parts.append(f"Egg moves (via breeding): {', '.join(egg_moves)}.")

        # Tutor moves
        tutor_rows = by_method.get("3", [])
        if tutor_rows:
            tutor_moves = sorted({move_names.get(r["move_id"], "unknown") for r in tutor_rows})
            parts.append(f"Move tutor moves: {', '.join(tutor_moves)}.")

        docs.append({"id": f"learnset-{p['identifier']}", "text": " ".join(parts)})

    out_path = "learnset_docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} learnset documents to {out_path}")
    print("\nSample: Pikachu\n")
    for d in docs:
        if d["id"] == "learnset-pikachu":
            print(d["text"][:800])


if __name__ == "__main__":
    main()
