import json

with open("papers.json", "r") as f:
    data = json.load(f)

for work in data.get("results", []):
    title = work.get("display_name", "No Title")
    print(f"\nTitle: {title}")
    print(f"Year: {work.get('publication_year')} | Citations: {work.get('cited_by_count')}")
    
    inv_index = work.get("abstract_inverted_index", {})
    if inv_index:
        words = max([max(pos) for pos in inv_index.values()]) + 1
        abstract = [""] * words
        for word, positions in inv_index.items():
            for p in positions:
                abstract[p] = word
        print("Abstract:", " ".join(abstract))
    else:
        print("Abstract: None")
