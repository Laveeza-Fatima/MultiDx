
import time
from common import load_test, load_results
from rag_case import run_case, K
from llm import usage_summary

cases = load_test()

print("=" * 70)
print("MULTIDX - RESUMABLE RAG CASE RUNNER")
print("=" * 70)
print("K =", K)

existing = load_results("rag_case")
print("Already completed:", len(existing))

for c in cases:
    case_id = str(c["case_id"])
    record = existing.get(case_id, {})

    if record.get("diseases"):
        print(f"[SKIP] Case {case_id} - already completed")
        continue

    t = time.time()
    print(f"\nProcessing case {case_id} | GOLD: {c['diagnosis']}")

    d, cached = run_case(c)

    print(
        f"tokens={d['tokens']} "
        f"cached={cached} "
        f"parsed={len(d['diseases'])} "
        f"secs={time.time()-t:.1f}"
    )

    print("Retrieved train diagnoses:", d["retrieved_diagnoses"])

    for i, diagnosis in enumerate(d["diseases"], 1):
        print(f"  {i}. {diagnosis}")

print("\n" + "=" * 70)
print("RAG CASE RUN COMPLETED")
print("=" * 70)
print("Usage:", usage_summary())
