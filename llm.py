import os, json, hashlib, time, re, threading
from pathlib import Path
import openai
from openai import OpenAI

CACHE_DIR = Path("cache"); CACHE_DIR.mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)
USAGE_LOG = Path("outputs/usage.jsonl")
MODEL = os.environ.get("MULTIDX_MODEL", "openai/gpt-oss-120b")
MAX_SLEEP = 120  # if Groq asks us to wait longer than this, stop and tell the user

client = OpenAI(api_key=os.environ["GROQ_API_KEY"],
                base_url="https://api.groq.com/openai/v1")
_lock = threading.Lock()


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def call_llm(prompt, module, case_id, system=None, max_tokens=2048,
             temperature=0.0, model=None):
    """Cached chat call. Returns {'text','raw','usage','cached'}."""
    model = model or MODEL
    key_src = json.dumps([model, system, prompt, max_tokens, temperature])
    h = hashlib.sha256(key_src.encode()).hexdigest()[:32]
    path = CACHE_DIR / f"{module}_{h}.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        d["cached"] = True
        return d

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(8):
        try:
            r = client.chat.completions.create(
                model=model, messages=messages,
                max_tokens=max_tokens, temperature=temperature)
            raw = r.choices[0].message.content or ""
            u = r.usage
            usage = {"prompt": u.prompt_tokens, "completion": u.completion_tokens,
                     "total": u.total_tokens}
            out = {"text": strip_think(raw), "raw": raw, "usage": usage}
            path.write_text(json.dumps(out), encoding="utf-8")
            with _lock:
                with open(USAGE_LOG, "a") as f:
                    f.write(json.dumps({"module": module, "case_id": case_id,
                                        "model": model, **usage}) + "\n")
            out["cached"] = False
            return out
        except openai.RateLimitError as e:
            wait = 20
            try:
                wait = float(e.response.headers.get("retry-after", 20))
            except Exception:
                pass
            if wait > MAX_SLEEP:
                raise RuntimeError(
                    f"Rate limit: Groq wants a {wait:.0f}s wait (daily cap?). "
                    "Stop and rerun later; the cache keeps finished work.") from e
            print(f"[rate limit] sleeping {wait + 1:.0f}s")
            time.sleep(wait + 1)
        except (openai.APIConnectionError, openai.APITimeoutError):
            time.sleep(2 ** attempt)
        except openai.APIStatusError as e:
            if e.status_code >= 500:
                time.sleep(2 ** attempt)
            else:
                raise  # 400/401/404 etc: bad model name, bad key, prompt too large
    raise RuntimeError("Too many retries")


def usage_summary():
    """Total tokens per module from the usage log."""
    tot = {}
    if USAGE_LOG.exists():
        for line in open(USAGE_LOG):
            d = json.loads(line)
            tot[d["module"]] = tot.get(d["module"], 0) + d["total"]
    return tot