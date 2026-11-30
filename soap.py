from llm import call_llm
from common import parse_diseases, save_result

FORMAT = ("Finally, write the heading 'TOP 10 DIAGNOSES:' followed by a numbered "
          "list of the 10 most likely diagnoses, most likely first, one per line, "
          "disease name only, covering many unique possibilities.")

SOAP_PROMPT = """Read the following case presentation and give the most likely diagnosis.
First, classify all extracted facts into these categories:
**S - Subjective**: patient-reported symptoms, complaints, history of present illness, medication use, relevant negatives. Include time-related info.
**O - Objective**: clinician-observed findings: physical exam, lab/imaging findings, vital signs, other measurable data.
**A - Assessment**: if any differential diagnoses or suspected conditions are mentioned in the text, extract them here; otherwise write "Not provided".
**P - Plan**: if the text includes management plans, tests ordered, or treatments, include them; otherwise write "Not provided".
Then give brief reasoning for the diagnosis, naming the key findings that support or argue against each leading candidate.
""" + FORMAT + """

----------------------------------------
CASE PRESENTATION
----------------------------------------
{case}"""

BASE_PROMPT = """Read the following case presentation and give the most likely diagnosis.
First give brief reasoning, naming the key findings that support or argue against each leading candidate.
""" + FORMAT + """

----------------------------------------
CASE PRESENTATION
----------------------------------------
{case}"""

def _run(module, template, case, max_tokens=4096):
    r = call_llm(template.format(case=case["case_prompt"]),
                 module, case["case_id"], max_tokens=max_tokens)
    d = {"diseases": parse_diseases(r["text"]), "trace": r["text"],
         "tokens": r["usage"]["total"]}
    save_result(module, case["case_id"], d)
    return d, r["cached"]

def run_soap(case):
    return _run("soap", SOAP_PROMPT, case)

def run_baseline(case):
    return _run("baseline", BASE_PROMPT, case)