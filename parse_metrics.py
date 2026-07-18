import json

with open("papers.json", "r") as f:
    data = json.load(f)

for work in data.get("results", []):
    inv_index = work.get("abstract_inverted_index", {})
    if inv_index:
        words = max([max(pos) for pos in inv_index.values()]) + 1
        abstract = [""] * words
        for word, positions in inv_index.items():
            for p in positions:
                abstract[p] = word
        abstract_text = " ".join(abstract)
        
        if "AUC" in abstract_text.upper() or "C-INDEX" in abstract_text.upper() or "ACCURACY" in abstract_text.upper():
            print(f"\nTitle: {work.get('display_name')}")
            print(f"Metrics in Abstract: {abstract_text}")
