PYTHON ?= python3
VENV_PY ?= .venv/bin/python

.PHONY: help check test audit bench clean-media sync-db grade

help:
	@echo "Clip ML Lab — Frontier-Lab Dev Commands"
	@echo "  make check        Run full repository audit + pytest suite (mirrors CI)"
	@echo "  make test         Run pytest unit & integration tests"
	@echo "  make audit        Validate registry.json, zero-media compliance & sterilization"
	@echo "  make bench        Run PrismBench 1.0 multi-track benchmark & update leaderboard"
	@echo "  make sync-db      Sync local JSONL telemetry into SQLite"
	@echo "  make grade        Grade 1-day (24h) and 1-week (168h) prospective predictions"
	@echo "  make clean-media  Verify/purge zero residual audio/video files"

audit:
	$(PYTHON) scripts/audit_repo.py

test:
	$(PYTHON) -m pytest -q

check: audit test

bench:
	$(PYTHON) scripts/prism_bench.py --verify-gates

sync-db:
	$(PYTHON) scripts/telemetry_db.py --sync

grade:
	$(PYTHON) scripts/prediction_tracker.py --grade

clean-media:
	$(PYTHON) scripts/cleanup_media.py
