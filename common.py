import json, re
from pathlib import Path

STAGE_DIR = Path("outputs/stage1"); STAGE_DIR.mkdir(parents=True, exist_ok=True)

def load_test():
    return json.load(open("outputs/test_cases.json", encoding="utf-8"))

def parse_diseases(text, marker="TOP 10 DIAGNOSES"):
    """Robustly extract numbered diagnoses from LLM output."""

    if not text:
        return []

    text = text.replace("\r", "")

    # If a diagnosis heading exists, begin from the last occurrence
    if marker and marker.lower() in text.lower():
        idx = text.lower().rfind(marker.lower())
        text = text[idx + len(marker):]

    out = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        # Remove markdown bullets and bold markers
        line = re.sub(r"^[\s>*#-]+", "", line)
        line = line.replace("**", "").strip()

        # Accept formats like:
        # 1. Diagnosis
        # 1) Diagnosis
        # **1. Diagnosis**
        # 1 - Diagnosis
        m = re.match(r"^(\d{1,2})\s*[\.\)\:\-]\s*(.+)$", line)

        if not m:
            continue

        name = m.group(2).strip()

        # Remove markdown formatting
        name = name.strip("*").strip()

        # Remove trailing explanation if separated by dash
        name = re.sub(r"\s+[–—]\s+.*$", "", name)

        # Avoid duplicate diagnoses
        if name and name.lower() not in [d.lower() for d in out]:
            out.append(name)

    return out[:10]
def load_results(module):
    p = STAGE_DIR / f"{module}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

def save_result(module, case_id, data):
    res = load_results(module)
    res[str(case_id)] = data
    (STAGE_DIR / f"{module}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")