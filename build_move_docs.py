"""
Builds one natural-language document per move: type, damage class, power,
accuracy, PP, target, and its full effect description (including secondary
effects like ailment chance, flinch chance, stat changes).

Output: move_docs.jsonl
"""

import json
from common import load_csv, english_name_map, build_lookup


def main():
    moves = load_csv("moves.csv")
    move_names = english_name_map(load_csv("move_names.csv"), "move_id")
    type_names = english_name_map(load_csv("type_names.csv"), "type_id")
    damage_class_prose = {
        r["move_damage_class_id"]: r
        for r in load_csv("move_damage_class_prose.csv")
        if r["local_language_id"] == "9"
    }
    effect_prose = {
        r["move_effect_id"]: r
        for r in load_csv("move_effect_prose.csv")
        if r["local_language_id"] == "9"
    }
    target_prose = {
        r["move_target_id"]: r
        for r in load_csv("move_target_prose.csv")
        if r["local_language_id"] == "9"
    }
    meta = build_lookup(load_csv("move_meta.csv"), "move_id")
    ailment_names = english_name_map(load_csv("move_meta_ailment_names.csv"), "move_meta_ailment_id")

    docs = []
    for m in moves:
        mid = m["id"]
        name = move_names.get(mid, m["identifier"])
        type_name = type_names.get(m["type_id"], "unknown")
        dmg_class = damage_class_prose.get(m["damage_class_id"], {}).get("name", "unknown")

        power = m["power"] if m["power"] else "no direct damage"
        accuracy = f"{m['accuracy']}%" if m["accuracy"] else "always hits (no accuracy check)"
        pp = m["pp"] or "unknown"
        priority = m["priority"]

        effect = effect_prose.get(m["effect_id"], {})
        effect_text = effect.get("effect", "").replace("$effect_chance", str(m["effect_chance"] or ""))
        target_text = target_prose.get(m["target_id"], {}).get("name", "")

        parts = [
            f"{name} is a {type_name}-type {dmg_class} move.",
            f"Power: {power}. Accuracy: {accuracy}. PP: {pp}.",
        ]
        if priority and priority != "0":
            parts.append(f"Priority: {priority}.")
        if target_text:
            parts.append(f"Target: {target_text}.")
        if effect_text:
            parts.append(f"Effect: {effect_text.strip()}")

        meta_row = meta.get(mid)
        if meta_row:
            extras = []
            ailment = ailment_names.get(meta_row["meta_ailment_id"], "none")
            if ailment and ailment.lower() != "none" and meta_row.get("ailment_chance", "0") != "0":
                extras.append(f"{meta_row['ailment_chance']}% chance to cause {ailment}")
            if meta_row.get("flinch_chance", "0") != "0":
                extras.append(f"{meta_row['flinch_chance']}% chance to cause flinching")
            if meta_row.get("crit_rate", "0") != "0":
                extras.append(f"increased critical hit rate (+{meta_row['crit_rate']} stage)")
            if meta_row.get("drain", "0") not in ("0", ""):
                drain = int(meta_row["drain"])
                if drain > 0:
                    extras.append(f"drains {drain}% of damage dealt as HP")
                else:
                    extras.append(f"user takes recoil equal to {abs(drain)}% of damage dealt")
            if meta_row.get("healing", "0") not in ("0", ""):
                extras.append(f"heals {meta_row['healing']}% of user's max HP")
            if extras:
                parts.append("Additional effects: " + ", ".join(extras) + ".")

        docs.append({"id": m["identifier"], "text": " ".join(parts)})

    out_path = "move_docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} move documents to {out_path}")
    print("\nSample records:\n")
    for d in docs[:2]:
        print(d["text"])
        print()
    # Find Thunderbolt and Toxic by id for a richer sanity check
    for target in ("thunderbolt", "toxic"):
        for d in docs:
            if d["id"] == target:
                print(d["text"])
                print()


if __name__ == "__main__":
    main()
