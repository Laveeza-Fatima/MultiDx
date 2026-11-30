from common import load_test, load_results
from soap import run_soap, run_baseline
from llm import usage_summary

cases = load_test()

agents = [
    ("baseline", run_baseline),
    ("soap", run_soap),
]

print("=" * 70)
print("MULTIDX - RESUMABLE BASELINE & SOAP RUNNER")
print("=" * 70)

for name, fn in agents:

    existing = load_results(name)

    print(f"\n{'=' * 70}")
    print(f"RUNNING AGENT: {name.upper()}")
    print(f"Already completed: {len(existing)}")
    print("=" * 70)

    for c in cases:

        case_id = str(c["case_id"])

        # Skip cases that already have valid predictions
        record = existing.get(case_id, {})

        if record.get("diseases"):
            print(f"[SKIP] Case {case_id} - already completed")
            continue

        print(f"\nProcessing case {case_id} | GOLD: {c['diagnosis']}")

        d, cached = fn(c)

        print(
            f"[{name}] tokens={d['tokens']} "
            f"cached={cached} "
            f"parsed={len(d['diseases'])}"
        )

        for i, diagnosis in enumerate(d["diseases"], 1):
            print(f"  {i}. {diagnosis}")

print("\n" + "=" * 70)
print("RUN COMPLETED")
print("=" * 70)

print("\nUsage per module:", usage_summary())