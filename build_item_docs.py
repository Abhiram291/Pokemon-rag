"""
Builds one natural-language document per item: category, cost, fling
behavior, and its full effect description (held-item / usable-item text).

Output: item_docs.jsonl
"""

import json
from common import load_csv, english_name_map, build_lookup, clean_text


def main():
    items = load_csv("items.csv")
    item_names = english_name_map(load_csv("item_names.csv"), "item_id")
    category_names = english_name_map(load_csv("item_category_prose.csv"), "item_category_id")
    categories = build_lookup(load_csv("item_categories.csv"), "id")
    effect_prose = {
        r["item_id"]: r
        for r in load_csv("item_prose.csv")
        if r["local_language_id"] == "9"
    }
    fling_effects = {
        r["item_fling_effect_id"]: r["effect"]
        for r in load_csv("item_fling_effect_prose.csv")
        if r["local_language_id"] == "9"
    }

    # Latest English flavor text per item (highest version_group_id available)
    flavor_by_item: dict[str, str] = {}
    for r in load_csv("item_flavor_text.csv"):
        if r["language_id"] != "9":
            continue
        item_id = r["item_id"]
        vg = int(r["version_group_id"])
        if item_id not in flavor_by_item or vg > flavor_by_item[item_id][0]:
            flavor_by_item[item_id] = (vg, r["flavor_text"])

    docs_by_identifier: dict[str, dict] = {}
    for it in items:
        iid = it["id"]
        has_localized_name = iid in item_names
        name = item_names.get(iid, it["identifier"])
        cat = categories.get(it["category_id"], {})
        cat_name = category_names.get(it["category_id"], "uncategorized")
        cost = it["cost"] if it["cost"] and it["cost"] != "0" else "not sold"

        parts = [f"{name} is an item in category '{cat_name}'."]
        if cost != "not sold":
            parts.append(f"Cost: {cost} Poke Dollars.")

        effect = effect_prose.get(iid, {}).get("effect", "")
        if effect:
            parts.append(f"Effect: {clean_text(effect)}")

        if it["fling_power"]:
            parts.append(f"Fling power: {it['fling_power']}.")
        if it["fling_effect_id"]:
            fling = fling_effects.get(it["fling_effect_id"])
            if fling:
                parts.append(f"When flung at a target: {fling}")

        flavor = flavor_by_item.get(iid)
        if flavor:
            parts.append(f"Description: {clean_text(flavor[1])}")

        # PokeAPI occasionally has two different item ids sharing the same
        # identifier (e.g. "roseli-berry" appears as both id 723 and id
        # 2279, the second a sparse duplicate with no localized name/effect
        # text). Keep whichever version is more complete rather than
        # emitting both -- a near-duplicate stub doc adds noise without
        # adding coverage, and a duplicate id would crash Chroma's upsert.
        identifier = it["identifier"]
        candidate = {"id": identifier, "text": " ".join(parts), "_quality": (has_localized_name, bool(effect))}
        existing = docs_by_identifier.get(identifier)
        if existing is None or candidate["_quality"] > existing["_quality"]:
            docs_by_identifier[identifier] = candidate

    docs = [{"id": d["id"], "text": d["text"]} for d in docs_by_identifier.values()]

    out_path = "item_docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} item documents to {out_path}")
    print("\nSample records:\n")
    for target in ("leftovers", "master-ball", "choice-band"):
        for d in docs:
            if d["id"] == target:
                print(d["text"])
                print()


if __name__ == "__main__":
    main()
