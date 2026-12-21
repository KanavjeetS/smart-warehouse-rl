PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu
EPISODES ?= 25
SEED ?= 7
CHECKPOINT ?= saved_models/dtqnetwork.pt

.PHONY: help setup lint format typecheck test check audit train eval bench clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-10s %s\n", $$1, $$2}'

setup:  ## Create .venv with CPU-only PyTorch and the dev extras
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install torch --index-url $(TORCH_INDEX)
	$(BIN)/python -m pip install --upgrade "setuptools>=84.1" -e ".[dev]"

lint:  ## Ruff lint + format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:  ## Auto-format and fix lint
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

typecheck:  ## mypy (strict)
	$(BIN)/mypy

test:  ## pytest with coverage
	$(BIN)/pytest --cov --cov-report=term-missing

check: lint typecheck test  ## Everything CI runs

audit:  ## Dependency vulnerability audit
	$(BIN)/pip-audit --skip-editable

train:  ## Train DTQNetwork (EPISODES, SEED, CHECKPOINT)
	$(BIN)/python -m smart_warehouse.train --episodes $(EPISODES) --seed $(SEED) --output $(CHECKPOINT)

eval:  ## Greedy evaluation of CHECKPOINT
	$(BIN)/python -m smart_warehouse.evaluate --checkpoint $(CHECKPOINT)

bench:  ## Full baseline benchmark (5 seeds, ~30 min on 4 CPU cores); writes results/
	$(BIN)/python -m smart_warehouse.benchmark --seeds 0 1 2 3 4 --episodes 100 --eval-episodes 50 --workers 4 --out results

clean:  ## Remove caches and build output
	rm -rf .mypy_cache .ruff_cache .pytest_cache .coverage coverage.xml htmlcov build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
