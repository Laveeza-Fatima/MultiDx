
import os
import re
from collections import Counter

from common import load_test, save_result
from llm import call_llm


K = int(os.environ.get("MULTIDX_REASONING_K", 8))
MAX_TRACE_CHARS = 500


def tokenize(text):
    return set(
        re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", str(text).lower())
    )


def get_reasoning_steps(text):
    text = str(text or "").strip()

    # Split numbered reasoning steps
    parts = re.split(r"(?m)^\s*\d+\.\s+", text)

    steps = [
        p.strip()
        for p in parts
        if len(p.strip()) > 40
    ]

    # If numbered splitting did not work, split by paragraphs
    if len(steps) <= 1:
        steps = [
            p.strip()
            for p in re.split(r"\n\s*\n", text)
            if len(p.strip()) > 40
        ]

    return steps



def load_reasoning_index():
    import json

    train_path = "outputs/train_db.json"

    with open(train_path, "r", encoding="utf-8") as f:
        train = json.load(f)

    index = []

    for case in train:
        # Dataset already provides pre-extracted reasoning steps
        steps = case.get("steps", [])

        # Fallback if steps are missing
        if not steps:
            steps = get_reasoning_steps(case.get("reasoning", ""))

        for step in steps:
            if not isinstance(step, str):
                continue

            step = step.strip()

            if len(step) < 30:
                continue

            index.append({
                "case_id": case["case_id"],
                "diagnosis": case.get("diagnosis", ""),
                "step": step[:MAX_TRACE_CHARS],
                "tokens": tokenize(step)
            })

    return index

def retrieve_reasoning(case, index, k=K):
    query = tokenize(case.get("case_prompt", ""))

    scored = []

    for item in index:
        overlap = len(query & item["tokens"])

        if overlap == 0:
            continue

        # Jaccard similarity
        score = overlap / max(1, len(query | item["tokens"]))

        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Avoid retrieving many fragments from the same case
    selected = []
    seen_cases = set()

    for score, item in scored:
        if item["case_id"] in seen_cases:
            continue

        selected.append({
            "score": round(score, 4),
            "case_id": item["case_id"],
            "diagnosis": item["diagnosis"],
            "step": item["step"]
            })

        seen_cases.add(item["case_id"])

        if len(selected) >= k:
            break

    return selected


REASONING_PROMPT = """
You are a medical diagnostic reasoning assistant.

Analyze the clinical case using the case information and retrieved
reasoning examples as inspiration, but do not blindly copy their diagnoses.

Generate the 10 most likely differential diagnoses.

Prioritize:
- Findings directly supported by the case
- Important positive and negative clinical findings
- Disease mechanisms that explain the presentation
- Dangerous diagnoses that must not be missed

Retrieved reasoning fragments are from other patients and may not be relevant.

Return your answer in exactly this format:

TOP 10 DIAGNOSES
1. Diagnosis
2. Diagnosis
3. Diagnosis
4. Diagnosis
5. Diagnosis
6. Diagnosis
7. Diagnosis
8. Diagnosis
9. Diagnosis
10. Diagnosis
"""


def run_case(case, index):
    retrieved = retrieve_reasoning(case, index)

    reasoning_text = "\n\n".join(
        [
            f"[Retrieved case {r['case_id']} | "
            f"Diagnosis: {r['diagnosis']} | "
            f"Similarity: {r['score']}]\n{r['step']}"
            for r in retrieved
        ]
    )

    prompt = f"""
CLINICAL CASE:
{case['case_prompt']}

RETRIEVED REASONING FRAGMENTS:
{reasoning_text}

Based on the clinical case, generate your differential diagnosis.
"""

    result = call_llm(
        prompt,
        "rag_reasoning",
        case["case_id"],
        system=REASONING_PROMPT,
        max_tokens=2048
    )

    output = {
        "case_id": case["case_id"],
        "gold_diagnosis": case.get("diagnosis"),
        "retrieved_reasoning": retrieved,
        "response": result
    }

    save_result("rag_reasoning", case["case_id"], output)

    return output


def main():
    test_cases = load_test()
    index = load_reasoning_index()

    print(f"Reasoning index size: {len(index)}")
    print(f"K = {K}")

    for case in test_cases[:3]:
        print("=" * 70)
        print(f"Case ID: {case['case_id']}")
        print(f"Gold: {case.get('diagnosis')}")

        result = run_case(case, index)

        print(f"Retrieved reasoning fragments: "
              f"{len(result['retrieved_reasoning'])}")

        print(result["response"])


if __name__ == "__main__":
    main()
