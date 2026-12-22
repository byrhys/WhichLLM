"""Offline replay of the first three accepted samples per covered model/group."""
from collections import Counter, defaultdict
import json
import re
import sys
from app import detector, SIZE, STOP_GAP, MIN_GAP
import lmfpd

def replay(path):
    models = {m:f for m,_,f,_ in detector._scorer.models}
    groups = defaultdict(list)
    with open(path) as samples:
        for row in map(json.loads,samples):
            model = row["model"]
            if model.startswith("claude-"):
                model = re.sub(r"4-([5-8])", r"4.\1", model.removesuffix("-20251001"))
            if row["status"] == "accepted" and model in models:
                groups[model,row["group_id"]].append(row["text"])
    results = Counter()
    for (model, group), answers in groups.items():
        if len(answers)<3:
            continue
        replies = []
        for answer in answers[:3]:
            numbers = lmfpd.parse_numbers(answer)[:SIZE]
            replies.append(dict(text=" ".join(map(str,numbers)), expected_count=SIZE))
            ranked = detector.analyze(replies)["results"]
            if not ranked:
                break
            gap = ranked[0]["score"]-ranked[1]["score"]
            if gap >= STOP_GAP:
                break
        if not ranked or gap < MIN_GAP:
            results["inconclusive"] += 1
        elif ranked[0]["model"] == model:
            results["exact"] += 1
        elif ranked[0]["family"] == models[model]:
            results["same_family"] += 1
        else:
            results["other_family"] += 1
    print(len(models),len(set(models.values())),results.total(),results)

if __name__ == "__main__":
    replay(sys.argv[1])
