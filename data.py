import json, random, re
from datasets import load_from_disk

SEED = 42
N_TEST = 50

def split_steps(reasoning):
    """Split on sequential markers '1. ', '2. ', '3. ' ... whether or not
    they are separated by newlines."""
    text = reasoning.strip()
    starts, n, pos = [], 1, 0
    while True:
        m = re.compile(r"(?:^|\s)%d\.\s" % n).search(text, pos)
        if not m:
            break
        starts.append(m.start())
        pos = m.end()
        n += 1
    if not starts:
        return [text]
    steps = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(text)
        steps.append(text[s:e].strip())
    return steps

def clean(row, idx):
    return {
        "case_id": idx,
        "pmcid": row["pmcid"],
        "case_prompt": row["case_prompt"],
        "reasoning": row["diagnostic_reasoning"],
        "steps": split_steps(row["diagnostic_reasoning"]),
        "diagnosis": row["final_diagnosis"],
    }

ds = load_from_disk("data/medcase")

# 1. Case database from the train split
train_db = [clean(r, i) for i, r in enumerate(ds["train"])]

# 2. Sample test cases with a fixed seed
test_all = ds["test"]
rng = random.Random(SEED)
chosen = rng.sample(range(len(test_all)), N_TEST)
test_cases = [clean(test_all[i], i) for i in chosen]

# 3. Leakage checks
train_pmcids = {r["pmcid"] for r in train_db}
overlap = [c["pmcid"] for c in test_cases if c["pmcid"] in train_pmcids]
train_prompts = {r["case_prompt"] for r in train_db}
dup_prompts = [c["case_id"] for c in test_cases if c["case_prompt"] in train_prompts]
print("PMCID overlap train/test:", len(overlap))
print("Identical prompts train/test:", len(dup_prompts))

# 4. Save
json.dump(train_db, open("outputs/train_db.json", "w"))
json.dump(test_cases, open("outputs/test_cases.json", "w"), indent=1)
json.dump([c["case_id"] for c in test_cases], open("outputs/test_ids.json", "w"))

# 5. Quick stats
print("Train DB size:", len(train_db))
print("Test cases:", len(test_cases))
print("Avg steps per reasoning (train):",
      round(sum(len(r["steps"]) for r in train_db) / len(train_db), 2))
print("Avg case_prompt chars:",
      round(sum(len(r["case_prompt"]) for r in train_db) / len(train_db)))
print("Example test diagnosis:", test_cases[0]["diagnosis"])
print("Example steps:", test_cases[0]["steps"][:2])

from collections import Counter
dist = Counter(len(r["steps"]) for r in train_db)
print("Step-count distribution:", sorted(dist.items())[:12])
print("Cases with only 1 step:", dist[1])
print("Test example steps:", len(test_cases[0]["steps"]))