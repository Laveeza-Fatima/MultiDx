import json, os, pickle, re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from llm import call_llm
from common import parse_diseases, save_result
from soap import FORMAT

K = int(os.environ.get("MULTIDX_K", 5))
MAX_CASE_CHARS = 400
MAX_REASON_CHARS = 350
INDEX_PATH = Path("cache/bm25.pkl")

STOP = set("a an the of and or in on at to for with was were is are be been by from as "
           "that this his her he she him they their it its had has have not no without "
           "after before during which who into than then there these those over under "
           "also but if due".split())

def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

_db = None; _bm25 = None

def get_index():
    global _db, _bm25
    if _bm25 is None:
        _db = json.load(open("outputs/train_db.json", encoding="utf-8"))
        if INDEX_PATH.exists():
            _bm25 = pickle.load(open(INDEX_PATH, "rb"))
        else:
            print("Building BM25 index (one time)...")
            _bm25 = BM25Okapi([tokenize(r["case_prompt"]) for r in _db])
            pickle.dump(_bm25, open(INDEX_PATH, "wb"))
    return _db, _bm25

def topk(case_prompt, k=K):
    db, bm25 = get_index()
    scores = bm25.get_scores(tokenize(case_prompt))
    idx = np.argsort(scores)[::-1][:k]
    return [db[i] for i in idx]

PROMPT = """Read the following case presentation and give the most likely diagnosis.
Here are some similar solved cases with their reasoning, to help you reason (they may or may not be the same disease as the new case):

{examples}

Now analyse the new case. First give brief reasoning, naming the key findings that support or argue against each leading candidate.
""" + FORMAT + """

----------------------------------------
CASE PRESENTATION
----------------------------------------
{case}"""

def fmt_examples(rows):
    parts = []
    for i, r in enumerate(rows, 1):
        parts.append(f"Example {i}:\nCase: {r['case_prompt'][:MAX_CASE_CHARS]}\n"
                     f"Reasoning: {r['reasoning'][:MAX_REASON_CHARS]}\n"
                     f"Final diagnosis: {r['diagnosis']}")
    return "\n\n".join(parts)

def run_case(case):
    rows = topk(case["case_prompt"])
    prompt = PROMPT.format(examples=fmt_examples(rows), case=case["case_prompt"])
    r = call_llm(prompt, "rag_case", case["case_id"], max_tokens=2048)
    d = {"diseases": parse_diseases(r["text"]), "trace": r["text"],
         "tokens": r["usage"]["total"],
         "retrieved_diagnoses": [x["diagnosis"] for x in rows]}
    save_result("rag_case", case["case_id"], d)
    return d, r["cached"]