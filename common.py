
import json
import re
from pathlib import Path

STAGE_DIR = Path("outputs/stage1")
STAGE_DIR.mkdir(parents=True, exist_ok=True)


def load_test():
    return json.load(open("outputs/test_cases.json", encoding="utf-8"))


def parse_diseases(text, marker="TOP 10 DIAGNOSES"):
    """Extract diagnoses from numbered lists or differential diagnosis tables."""

    if not text:
        return []

    text = text.replace("\r", "")
    out = []

    def add(name):
        name = name.strip().strip("*").strip()
        name = re.sub(r"\s+", " ", name)
        name = re.sub(r"\s+[–—]\s+.*$", "", name)

        if not name:
            return

        if name.lower() not in [d.lower() for d in out]:
            out.append(name)

    # 1. Try the numbered TOP 10 DIAGNOSES section.
    if marker and marker.lower() in text.lower():
        idx = text.lower().rfind(marker.lower())
        section = text[idx + len(marker):]

        for line in section.splitlines():
            line = re.sub(r"^[\s>*#-]+", "", line.strip())
            line = line.replace("**", "").strip()

            m = re.match(r"^\d{1,2}\s*[\.\)\:\-]\s*(.+)$", line)

            if m:
                add(m.group(1))

        if out:
            return out[:10]

    # 2. Try numbered diagnoses throughout the response.
    for line in text.splitlines():
        line = re.sub(r"^[\s>*#-]+", "", line.strip())
        line = line.replace("**", "").strip()

        m = re.match(r"^\d{1,2}\s*[\.\)\:\-]\s*(.+)$", line)

        if m:
            add(m.group(1))

    if out:
        return out[:10]

    # 3. Fallback: extract diagnoses from Markdown tables.
    for line in text.splitlines():

        if "|" not in line:
            continue

        cells = [cell.strip() for cell in line.split("|")]

        if len(cells) < 2:
            continue

        candidate = cells[1].replace("**", "").strip()
        candidate = candidate.strip("*").strip()

        # Skip table headings.
        if candidate.lower() in {
            "candidate diagnosis",
            "candidate diagnoses",
            "diagnosis",
            "differential diagnosis"
        }:
            continue

        # Skip empty rows and separator rows.
        if not candidate or re.fullmatch(r"[-:\s]+", candidate):
            continue

        # Remove numbering if present.
        candidate = re.sub(
            r"^\d{1,2}\s*[\.\)\:\-]\s*",
            "",
            candidate
        )

        add(candidate)

    return out[:10]


def load_results(module):
    p = STAGE_DIR / f"{module}.json"

    return (
        json.loads(p.read_text(encoding="utf-8"))
        if p.exists()
        else {}
    )


def save_result(module, case_id, data):
    res = load_results(module)
    res[str(case_id)] = data

    (STAGE_DIR / f"{module}.json").write_text(
        json.dumps(res, indent=1),
        encoding="utf-8"
    )
