PYTHON ?= python3
VENV_PY ?= .venv/bin/python

.PHONY: help check test test-rust audit bench lab clean-media clean sync-db grade

help:
	@echo "Clip ML Lab — Lume Family Dev Commands"
	@echo "  make check        Run repo audit + pytest + Rust harness tests (mirrors CI)"
	@echo "  make test         Run pytest unit & integration tests"
	@echo "  make test-rust    Run Cargo unit tests for the Rust Lume harness"
	@echo "  make audit        Validate registry.json, zero-media compliance & sterilization"
	@echo "  make bench        Run Lume Prova 1.0 multi-track benchmark & update leaderboard"
	@echo "  make lab          Launch unified local Lume Lab web hub (./lume lab)"
	@echo "  make sync-db      Sync local JSONL telemetry into SQLite"
	@echo "  make grade        Grade 1-day (24h) and 1-week (168h) prospective predictions"
	@echo "  make clean-media  Verify/purge zero residual audio/video files"
	@echo "  make clean        Purge Python caches, pytest cache & residual media"

audit:
	$(PYTHON) scripts/audit_repo.py

test:
	$(PYTHON) -m pytest -q

test-rust:
	cargo test --manifest-path harness/Cargo.toml

check: audit test test-rust

bench:
	$(PYTHON) scripts/prism_bench.py --verify-gates

lab:
	./lume lab

sync-db:
	$(PYTHON) scripts/telemetry_db.py --sync

grade:
	$(PYTHON) scripts/prediction_tracker.py --grade

clean-media:
	$(PYTHON) scripts/cleanup_media.py

clean: clean-media
	find scripts tests -name '__pycache__' -type d -exec rm -rf {} +
	rm -rf .pytest_cache
