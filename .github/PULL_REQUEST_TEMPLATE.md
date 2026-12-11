## Summary

Describe the change, why it is needed, and any trade-offs.

## Type of Change

- [ ] Bug fix
- [ ] New feature / enhancement
- [ ] Performance optimization (include before vs. after `scripts/benchmark.py` metrics)
- [ ] Documentation / repository polish

## Verification Checklist

- [ ] `python3 -m pytest -q` passes locally
- [ ] `ruff check .` passes with zero warnings
- [ ] `python3 -m compileall -q src tests conftest.py scripts` passes
- [ ] No `.db`, `-wal`, `-shm`, `.env`, `data/`, or temporary files included
- [ ] Updated `README.md` / `CHANGELOG.md` if public behavior changed
