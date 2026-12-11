# Contributing to unified-memory-bot

Thank you for your interest in contributing to `unified-memory-bot`!

## Local Development Setup

1. Clone the repository and create a virtual environment:

```bash
cd unified-memory-bot
python3 -m venv .venv
source .venv/bin/activate
```

2. Install the package in editable mode with test and lint dependencies:

```bash
pip install -e ".[test]" ruff
```

## Running Tests, Linting, and Checks

Run the full offline test suite:

```bash
python3 -m pytest -q
```

Run the linter:

```bash
ruff check .
```

Verify bytecode compilation across source, tests, and scripts:

```bash
python3 -m compileall -q src tests conftest.py scripts
```

## Running Benchmarks

If your change affects storage, indexing, conflict resolution, or retrieval performance, run the benchmark suite before and after your changes and include the comparison in your pull request:

```bash
python3 scripts/benchmark.py
```

## Pull Request Checklist

Before opening a pull request, please verify:

- [ ] `python3 -m pytest -q` passes locally
- [ ] `ruff check .` passes with zero warnings
- [ ] `python3 -m compileall -q src tests conftest.py scripts` passes
- [ ] No `.db`, `-wal`, `-shm`, `.env`, `data/`, or temporary files included
- [ ] Updated `README.md` / `CHANGELOG.md` if public behavior changed
- [ ] Performance changes include before vs. after `python3 scripts/benchmark.py` metrics
