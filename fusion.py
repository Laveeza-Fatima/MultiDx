
from collections import defaultdict
import re

from common import (
    load_test,
    load_results,
    save_result,
    parse_diseases
)

AGENTS = [
    "baseline",
    "soap",
    "rag_case",
    "rag_reasoning",
    "web_agent",
]

TOP_K = 10


def normalize_diagnosis(name):
    """Normalize diagnosis strings for matching."""

    name = str(name).lower().strip()
    name = name.replace("**", "")
    name = re.sub(r"\([^)]*\)", "", name)
    name = re.sub(r"[^a-z0-9\s]", " ", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()


def get_diagnoses(record):
    if not record:
        return []

    # Different agents store their predictions using different field names
    diagnoses = (
        record.get("diagnoses")
        or record.get("diseases")
        or []
    )

    # If diagnoses are already a list, use them
    if isinstance(diagnoses, list) and diagnoses:
        return diagnoses[:10]

    # Otherwise, recover diagnoses from the agent's text response
    text = (
        record.get("text")
        or record.get("raw")
        or record.get("response")
        or record.get("trace")
        or ""
    )

    # Handle response stored as a dictionary
    if isinstance(text, dict):
        text = text.get("text") or text.get("content") or str(text)

    return parse_diseases(str(text))[:10]


def fuse_case(case):
    """Rank diagnoses by rank-weighted multi-agent voting."""

    case_id = str(case["case_id"])

    scores = defaultdict(float)
    appearances = defaultdict(int)
    original_names = defaultdict(list)
    agent_predictions = {}

    for agent in AGENTS:
        results = load_results(agent)
        record = results.get(case_id, {})

        diagnoses = get_diagnoses(record)
        agent_predictions[agent] = diagnoses

        # Higher-ranked diagnoses receive more points
        for rank, diagnosis in enumerate(diagnoses, start=1):

            key = normalize_diagnosis(diagnosis)

            if not key:
                continue

            points = TOP_K + 1 - rank

            scores[key] += points
            appearances[key] += 1
            original_names[key].append(diagnosis)

    # Sort by:
    # 1. Total weighted points
    # 2. Number of supporting agents
    # 3. Alphabetical tie-breaker
    ranked = sorted(
        scores.keys(),
        key=lambda d: (
            -scores[d],
            -appearances[d],
            d
        )
    )

    final_diagnoses = []

    for key in ranked[:TOP_K]:
        names = original_names[key]

        # Use the shortest original name as representative
        representative = min(names, key=len)

        final_diagnoses.append({
            "diagnosis": representative,
            "score": scores[key],
            "agent_support": appearances[key],
            "supporting_agents": [
                agent for agent, preds in agent_predictions.items()
                if any(normalize_diagnosis(p) == key for p in preds)
            ]
        })

    output = {
        "case_id": case["case_id"],
        "gold_diagnosis": case.get("diagnosis"),
        "final_diagnoses": final_diagnoses,
        "agent_predictions": agent_predictions
    }

    save_result("fusion", case_id, output)

    return output


def main():

    test_cases = load_test()

    print("MULTIDX STAGE 2 - FUSION")
    print("=" * 70)

    # Test first 3 cases initially
    for case in test_cases:

        result = fuse_case(case)

        print("=" * 70)
        print("Case ID:", result["case_id"])
        print("Gold:", result["gold_diagnosis"])

        print("\nFINAL RANKING:")

        for rank, item in enumerate(
            result["final_diagnoses"], start=1
        ):
            print(
                f"{rank}. {item['diagnosis']} "
                f"| Score: {item['score']} "
                f"| Agent support: {item['agent_support']}/5"
            )

        print("\nAgent list sizes:")

        for agent, diagnoses in result["agent_predictions"].items():
            print(f"{agent}: {len(diagnoses)} diagnoses")


if __name__ == "__main__":
    main()
