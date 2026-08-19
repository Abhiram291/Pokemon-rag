"""
Builds one natural-language document per type describing its full damage
chart: what it's super effective against, not very effective against, and
has no effect on -- both as attacker and as defender.

Output: type_efficacy_docs.jsonl
"""

import json
from common import load_csv, english_name_map, group_by

REAL_TYPE_IDS = {str(i) for i in range(1, 19)}  # exclude ???/shadow/stellar oddities


def main():
    types = load_csv("types.csv")
    type_names = english_name_map(load_csv("type_names.csv"), "type_id")
    efficacy = load_csv("type_efficacy.csv")

    as_attacker = group_by(efficacy, "damage_type_id")
    as_defender = group_by(efficacy, "target_type_id")

    def bucket(rows, other_id_field):
        strong, weak, immune = [], [], []
        for r in rows:
            other_id = r[other_id_field]
            if other_id not in REAL_TYPE_IDS:
                continue
            name = type_names.get(other_id, "unknown")
            factor = int(r["damage_factor"])
            if factor == 200:
                strong.append(name)
            elif factor == 50:
                weak.append(name)
            elif factor == 0:
                immune.append(name)
        return strong, weak, immune

    docs = []
    for t in types:
        tid = t["id"]
        if tid not in REAL_TYPE_IDS:
            continue
        name = type_names.get(tid, t["identifier"].capitalize())

        atk_strong, atk_weak, atk_immune = bucket(as_attacker.get(tid, []), "target_type_id")
        def_strong, def_weak, def_immune = bucket(as_defender.get(tid, []), "damage_type_id")
        # note: when DEFENDING, "strong against" (super effective) means the
        # type TAKES more damage from that attacking type -- i.e. it's a weakness.

        parts = [f"{name} type damage chart."]
        if atk_strong:
            parts.append(f"{name} moves are super effective against: {', '.join(atk_strong)}.")
        if atk_weak:
            parts.append(f"{name} moves are not very effective against: {', '.join(atk_weak)}.")
        if atk_immune:
            parts.append(f"{name} moves have no effect on: {', '.join(atk_immune)}.")
        if def_strong:
            parts.append(f"{name}-type Pokemon are weak to (take 2x damage from): {', '.join(def_strong)}.")
        if def_weak:
            parts.append(f"{name}-type Pokemon resist (take 0.5x damage from): {', '.join(def_weak)}.")
        if def_immune:
            parts.append(f"{name}-type Pokemon are immune to: {', '.join(def_immune)}.")

        docs.append({"id": f"type-{t['identifier']}", "text": " ".join(parts)})

    out_path = "type_efficacy_docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} type efficacy documents to {out_path}")
    print("\nSample record:\n")
    print(docs[9]["text"])


if __name__ == "__main__":
    main()
