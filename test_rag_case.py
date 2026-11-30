import time
from common import load_test
from rag_case import run_case, K
from llm import usage_summary

print("K =", K)
for c in load_test()[:3]:
    t = time.time()
    d, cached = run_case(c)
    print("=" * 70)
    print("case_id:", c["case_id"], "| GOLD:", c["diagnosis"])
    print(f"tokens={d['tokens']} cached={cached} parsed={len(d['diseases'])} secs={time.time()-t:.1f}")
    print("Retrieved train diagnoses:", d["retrieved_diagnoses"])
    for i, x in enumerate(d["diseases"], 1):
        print(f"  {i}. {x}")
print(usage_summary())