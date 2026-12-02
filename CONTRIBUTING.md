# Contributing to lmbench

Thanks for helping. This is a small project, so the process is light.

## Setup

```bash
git clone https://github.com/Pravir-005/lmbench && cd lmbench
uv sync                 # installs everything, including dev tools, from uv.lock
uv run pytest           # no Ollama or GPU needed: the tests use fakes
uv run ruff check .     # lint
```

Please make sure `pytest` and `ruff check` pass before opening a pull request. If `ruff` reports fixable issues,
`uv run ruff check --fix .` applies them.

## Project layout

```
src/lmbench/
  cli.py              typer commands
  backends/           backend interface (base.py) and the Ollama implementation
  bench/              speed, memory, offload and context-scaling measurements
  quality/            graders, task suites (JSON files) and the runner
  scoring.py          profiles, scores, constraints and recommendations
  render.py           terminal / Markdown / HTML output
  pipeline.py         the `run` command's per-model pipeline
tests/                fast tests using fake backends
```

## Adding a quality task

Tasks are plain JSON in `src/lmbench/quality/suites/`. Each has an `id`, a `prompt`, a `grader` and a `spec`:

| Grader | `spec` fields |
|---|---|
| `exact` | `kind` (`number`, `choice` or `text`) and `answers`. The prompt must ask for a final `Answer: ...` line. |
| `json` | `type` (`object` or `array`), `fields` (name to type), `expected` (values that must match) |
| `rules` | `rules`: a list such as `{"type": "max_words", "value": 30}` (see `_check_rule` in `graders.py`) |
| `code` | `function` name and `tests`: a list of `{"args": [...], "expected": ...}` |

Rules for good tasks: one unambiguous correct outcome, checkable by code, and accept reasonable wording (for example,
`contains_any` with several spellings). Then add a known-good answer for your task to `REFERENCE` in
`tests/test_suites.py`; the tests check that it scores 1.0 and that an empty answer scores 0.

## Adding a backend

Implement the `Backend` protocol in `src/lmbench/backends/base.py`: `list_models`, `generate` (returning a
`GenerationResult` with timings in seconds), `running` and `unload`. Look at `ollama.py` for the pattern, and
add tests with a fake transport as in `tests/test_ollama_backend.py`.

## Good first issues

- Memory sampling for AMD (ROCm) and Apple Silicon
- A llama.cpp or LM Studio backend
- More quality tasks, especially harder ones that separate strong models
- A `compare` command for two result files
- Windows testing and fixes

## Sharing results

Run `lmbench run -o results.json` and open an issue with the file attached, plus your Ollama version and
`lmbench hardware --json`. Please only share results from one machine per file.
