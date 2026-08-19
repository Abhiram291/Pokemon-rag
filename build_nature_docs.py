"""
Builds one natural-language document per nature: which stat it raises,
which it lowers (or neutral if same), and its liked/disliked berry flavors.

Output: nature_docs.jsonl
"""

import json
from common import load_csv, english_name_map, build_lookup

FLAVOR_NAMES = {}  # filled from berry_flavors.csv


def main():
    natures = load_csv("natures.csv")
    nature_en_name = english_name_map(load_csv("nature_names.csv"), "nature_id")
    stats = build_lookup(load_csv("stats.csv"), "id")
    flavors = {
        r["contest_type_id"]: r["flavor"]
        for r in load_csv("contest_type_names.csv")
        if r["local_language_id"] == "9"
    }

    docs = []
    for n in natures:
        nid = n["id"]
        name = nature_en_name.get(nid, n["identifier"].capitalize())
        inc_id, dec_id = n["increased_stat_id"], n["decreased_stat_id"]

        if inc_id == dec_id:
            effect = "This is a neutral nature with no stat changes."
        else:
            inc_stat = stats.get(inc_id, {}).get("identifier", "unknown").replace("-", " ")
            dec_stat = stats.get(dec_id, {}).get("identifier", "unknown").replace("-", " ")
            effect = f"Raises {inc_stat} by 10% and lowers {dec_stat} by 10%."

        likes = flavors.get(n["likes_flavor_id"], "none")
        hates = flavors.get(n["hates_flavor_id"], "none")

        text = f"The {name} nature. {effect}"
        if likes != hates:
            text += f" Likes {likes}-flavored food, dislikes {hates}-flavored food."

        docs.append({"id": n["identifier"], "text": text})

    out_path = "nature_docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} nature documents to {out_path}")
    print("\nSample records:\n")
    for target in ("adamant", "modest", "hardy"):
        for d in docs:
            if d["id"] == target:
                print(d["text"])


if __name__ == "__main__":
    main()
