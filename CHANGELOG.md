# Changelog

All notable changes are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] - unreleased

First public release.

### Added
- `hardware`, `models`, `speed`, `context`, `quality`, `run`, `report` and `recommend` commands.
- Speed and time-to-first-token measurement from Ollama's timing data, with warm-up and median of several runs.
- Peak RAM and VRAM sampling, and CPU offload detection through Ollama's `/api/ps`.
- Context-size sweep that reloads the model at each size and records speed, memory and offload.
- 25 quality tasks in five suites (coding, json, reasoning, instruct, summarize) with deterministic graders.
- Scoring profiles (`balanced`, `coding`, `interactive`, `tight-memory`), a quality gate, and hard constraints
  (`--max-vram`, `--max-ram`, `--min-tps`, `--min-quality`).
- JSON result files that can be merged across commands, and Markdown / HTML reports.
