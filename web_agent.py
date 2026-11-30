import json
import re
from pathlib import Path

from ddgs import DDGS

from common import load_test, save_result, parse_diseases
from llm import call_llm


SEARCH_CACHE = Path("cache/web_search")
SEARCH_CACHE.mkdir(parents=True, exist_ok=True)

MAX_RESULTS = 5


def clean_text(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def get_search_results(case):
    """Search web for relevant evidence. Cache results per case."""

    case_id = case["case_id"]
    cache_path = SEARCH_CACHE / f"{case_id}.json"

    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached:
            return cached

    case_prompt = clean_text(case.get("case_prompt", ""))

    # Avoid sending a lengthy clinical narrative as a search query
    query = case_prompt[:250]

    results = []

    # Try primary query, then a shorter fallback
    queries = [
        query,
        query[:120] + " clinical diagnosis differential"
    ]

    for search_query in queries:
        try:
            with DDGS() as ddgs:
                hits = list(ddgs.text(search_query, max_results=5))

            if hits:
                for hit in hits:
                    results.append({
                        "title": clean_text(hit.get("title")),
                        "body": clean_text(hit.get("body")),
                        "url": hit.get("href", "")
                    })

                break

        except Exception as e:
            print(f"[Search attempt failed] {str(e)[:150]}")

    # Cache only successful results, so failed searches can retry
    if results:
        cache_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    return results

WEB_AGENT_PROMPT = """
You are a medical diagnostic reasoning agent.

Analyze the patient case using the clinical evidence provided by web search.

Instructions:
1. Identify the most important symptoms, clinical findings, laboratory results,
   imaging findings, and patient characteristics.
2. Use the retrieved evidence only when relevant to this case.
3. Do not blindly trust search snippets.
4. Generate a ranked differential diagnosis of 10 diagnoses.
5. Prioritize the most likely diagnosis based on the complete case.
6. Do not invent patient findings.
7. Do not provide treatment recommendations.

Output format:

**TOP 10 DIAGNOSES**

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


def run_web_agent(case):
    case_id = case["case_id"]

    print(f"Searching web for case {case_id}...")

    web_results = get_search_results(case)

    evidence = ""

    for i, result in enumerate(web_results, 1):
        evidence += (
            f"\n[Source {i}]\n"
            f"Title: {result['title']}\n"
            f"Snippet: {result['body']}\n"
            f"URL: {result['url']}\n"
        )

    if not evidence:
        evidence = "No web search evidence was available."

    prompt = f"""
PATIENT CASE:
{case.get('case_prompt', '')}

WEB SEARCH EVIDENCE:
{evidence}

Based on the patient case and retrieved evidence, generate the ranked
differential diagnosis.
"""

    result = call_llm(
        prompt=prompt,
        module="web_agent",
        case_id=case_id,
        system=WEB_AGENT_PROMPT,
        max_tokens=1200,
        temperature=0.0
    )

    diagnoses = parse_diseases(result["text"])

    output = {
        "case_id": case_id,
        "gold_diagnosis": case.get("diagnosis"),
        "diagnoses": diagnoses,
        "text": result["text"],
        "web_results": web_results,
        "usage": result.get("usage", {}),
        "cached": result.get("cached", False)
    }

    save_result("web_agent", case_id, output)

    return output


def main():
    test_cases = load_test()

    print("WEB AGENT")
    print("=" * 70)

    # Initially test only the first 3 cases
    for case in test_cases[:3]:
        print("=" * 70)
        print(f"Case ID: {case['case_id']}")
        print(f"Gold diagnosis: {case.get('diagnosis')}")

        result = run_web_agent(case)

        print("Search results retrieved:", len(result["web_results"]))
        print("Top diagnoses:")

        for i, diagnosis in enumerate(result["diagnoses"], 1):
            print(f"{i}. {diagnosis}")

        print("Usage:", result["usage"])
        print("Cached:", result["cached"])


if __name__ == "__main__":
    main()