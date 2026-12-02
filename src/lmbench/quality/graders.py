"""Deterministic graders. Each returns a Grade with a score from 0.0 to 1.0."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Grade:
    score: float
    detail: str


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks that some reasoning models put in the answer.
    An unfinished block (the model ran out of tokens while thinking) is removed too,
    which leaves an empty answer and therefore a score of 0."""
    return re.sub(r"<think>.*?(?:</think>|\Z)", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


# ---------------------------------------------------------------- exact answers
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def _first_number(text: str) -> float | None:
    m = _NUMBER.search(text)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", "").rstrip("."))
    except ValueError:
        return None


def _clean(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[*_`\"']", "", text)
    return text.strip(" .,;:!()[]<>") 


def grade_exact(spec: dict, output: str) -> Grade:
    """Looks for a final 'Answer: ...' line. kind = number | choice | text."""
    kind = spec.get("kind", "text")
    found = re.findall(r"answer\s*:\s*(.+)", output, flags=re.IGNORECASE)
    candidate = found[-1] if found else None
    if candidate is None and kind == "number":      # be lenient: use the last number written
        nums = _NUMBER.findall(output)
        candidate = nums[-1] if nums else None
    if candidate is None:
        return Grade(0.0, "no 'Answer:' line found")

    if kind == "number":
        got = _first_number(candidate)
        ok = got is not None and any(abs(got - float(a)) < 1e-6 for a in spec["answers"])
        return Grade(1.0 if ok else 0.0, f"got {candidate.strip()!r}, want {spec['answers'][0]}")

    got = _clean(candidate)
    if kind == "choice":
        m = re.match(r"([a-z])\b", got)
        got = m.group(1) if m else got
    ok = any(got == a.lower() or re.match(rf"{re.escape(a.lower())}\b", got) for a in spec["answers"])
    return Grade(1.0 if ok else 0.0, f"got {candidate.strip()!r}, want {spec['answers'][0]!r}")


# ------------------------------------------------------------------------- JSON
def _extract_json(text: str):
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    text = text.strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):          # find the first JSON value hiding inside other text
        if ch in "[{":
            try:
                return decoder.raw_decode(text[i:])[0]
            except ValueError:
                continue
    raise ValueError("no JSON found")


def _is_type(value, name: str) -> bool:
    if name == "string":
        return isinstance(value, str)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "array":
        return isinstance(value, list)
    if name == "object":
        return isinstance(value, dict)
    raise ValueError(f"unknown type {name!r}")


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b                       # in Python True == 1; we do not want that here
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


def grade_json(spec: dict, output: str) -> Grade:
    """Score = share of checks passed: valid JSON, right top-level type, field types, expected values."""
    try:
        obj = _extract_json(output)
    except ValueError:
        return Grade(0.0, "no valid JSON found")
    top = spec.get("type", "object")
    checks: list[bool] = []
    notes: list[str] = []

    def check(ok: bool, note: str) -> None:
        checks.append(ok)
        if not ok:
            notes.append(note)

    check(_is_type(obj, top), f"top level should be {top}")
    if top == "object" and isinstance(obj, dict):
        for key, typ in spec.get("fields", {}).items():
            check(key in obj and _is_type(obj[key], typ), f"'{key}' should be {typ}")
        for key, want in spec.get("expected", {}).items():
            check(key in obj and _same(obj[key], want), f"'{key}' should be {want!r}")
    elif top == "array" and isinstance(obj, list) and "expected" in spec:
        check(_same(obj, spec["expected"]), f"array should be {spec['expected']!r}")
    return Grade(sum(checks) / len(checks), "; ".join(notes) or "ok")


# ------------------------------------------------------------------------ rules
_BULLET = re.compile(r"^([-*\u2022]|\d+[.)])\s+")


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.strip().splitlines() if ln.strip()]


def _check_rule(rule: dict, text: str) -> bool:
    kind, value = rule["type"], rule.get("value")
    low = text.lower()
    if kind == "bullets":
        lines = _lines(text)
        bullets = [ln for ln in lines if _BULLET.match(ln)]
        return len(bullets) == rule["count"] and len(bullets) == len(lines)   # nothing but bullets
    if kind == "max_words":
        return len(text.split()) <= value
    if kind == "min_words":
        return len(text.split()) >= value
    if kind == "contains":
        return value.lower() in low
    if kind == "contains_any":
        return any(v.lower() in low for v in rule["values"])
    if kind == "not_word":
        return re.search(rf"\b{re.escape(value)}\b", text, flags=re.IGNORECASE) is None
    if kind == "lowercase":
        return text == text.lower()
    if kind == "starts_with":
        return text.strip().startswith(value)
    if kind == "ends_with":
        return text.strip().endswith(value)
    if kind == "max_lines":
        return len(_lines(text)) <= value
    if kind == "sentences":
        parts = [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
        return len(parts) == rule["count"]
    if kind == "comma_list":
        items = [i.strip().strip(".").lower() for i in text.strip().rstrip(".").split(",")]
        if len(items) != rule["count"] or len(_lines(text)) != 1:
            return False
        return items == sorted(items) if rule.get("sorted") else True
    raise ValueError(f"unknown rule type {kind!r}")


def grade_rules(spec: dict, output: str) -> Grade:
    """Score = share of rules satisfied. An empty answer always scores 0 (it would
    otherwise pass limits such as 'at most 35 words' for free)."""
    if not output.strip():
        return Grade(0.0, "empty answer")
    rules = spec["rules"]
    failed = [r["type"] + (f"({r.get('value', r.get('count', ''))})" if r["type"] != "lowercase" else "")
              for r in rules if not _check_rule(r, output)]
    return Grade((len(rules) - len(failed)) / len(rules),
                 "ok" if not failed else "failed rules: " + ", ".join(failed))


# ------------------------------------------------------------------------- code
_HARNESS = '''
import json, sys
job = json.loads(sys.stdin.read())
def norm(v):
    try:
        return json.loads(json.dumps(v))
    except Exception:
        return v
ns = {}
try:
    exec(compile(open("solution.py").read(), "solution.py", "exec"), ns)
    fn = ns[job["function"]]
except BaseException as e:
    print("@@RESULT@@" + json.dumps({"error": repr(e)}))
    sys.exit(0)
passed = 0
for t in job["tests"]:
    try:
        if norm(fn(*t["args"])) == t["expected"]:
            passed += 1
    except BaseException:
        pass
print("@@RESULT@@" + json.dumps({"passed": passed, "total": len(job["tests"])}))
'''


def _extract_code(text: str, function: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for b in blocks:
        if f"def {function}" in b:
            return b
    if blocks:
        return blocks[0]
    lines = text.splitlines()          # no code fence: start at the def line, stop where prose resumes
    start = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith(f"def {function}")), None)
    if start is None:
        return text
    while start > 0 and (not lines[start - 1].strip() or lines[start - 1].startswith(("import ", "from ", "#"))):
        start -= 1                     # keep the imports written just above the function
    keep: list[str] = []
    for ln in lines[start:]:
        if keep and ln.strip() and not ln[0].isspace() and not ln.startswith(("def ", "@", "#", "class ", "import ", "from ")):
            break
        keep.append(ln)
    return "\n".join(keep)


def _limit_resources() -> None:  # runs in the child process (POSIX only)
    """Best effort: some platforms (notably macOS) refuse some limits. A refused limit must not
    stop the code from running; the 10-second timeout in grade_code still applies."""
    import resource
    for name, limit in (("RLIMIT_CPU", 10), ("RLIMIT_AS", 1 << 30)):   # 10 CPU-seconds, 1 GiB of memory
        try:
            resource.setrlimit(getattr(resource, name), (limit, limit))
        except (ValueError, OSError, AttributeError):
            pass


def grade_code(spec: dict, output: str, timeout: float = 10.0) -> Grade:
    """Runs the model's code against hidden tests in a separate, time- and memory-limited process.

    NOTE: this executes model-generated code on your machine. Limits are applied, but the
    code is not network-isolated. Run it on a machine you control.
    """
    code = _extract_code(output, spec["function"])
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT")}
    with tempfile.TemporaryDirectory() as d:
        Path(d, "solution.py").write_text(code)
        Path(d, "harness.py").write_text(_HARNESS)
        job = json.dumps({"function": spec["function"], "tests": spec["tests"]})
        try:
            p = subprocess.run([sys.executable, "-I", "harness.py"], input=job, capture_output=True,
                               text=True, timeout=timeout, cwd=d, env=env,
                               preexec_fn=_limit_resources if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            return Grade(0.0, f"timed out after {timeout:.0f}s")
    for line in p.stdout.splitlines():
        if line.startswith("@@RESULT@@"):
            res = json.loads(line[len("@@RESULT@@"):])
            if "error" in res:
                return Grade(0.0, f"could not load function: {res['error'][:80]}")
            return Grade(res["passed"] / res["total"], f"{res['passed']}/{res['total']} tests passed")
    tail = (p.stderr.strip().splitlines() or ["no output"])[-1]
    return Grade(0.0, f"crashed: {tail[:80]}")


GRADERS = {"exact": grade_exact, "json": grade_json, "rules": grade_rules, "code": grade_code}

def grade_task(grader: str, spec: dict, output: str) -> Grade:
    cleaned = strip_think(output)
    if not cleaned:
        return Grade(0.0, "empty answer (nothing left after removing thinking)")
    return GRADERS[grader](spec, cleaned) 