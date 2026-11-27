# dispatch: reinforcement learning against optimisation for fleet dispatch.
# Every target runs through uv so the same interpreter and lock file are used everywhere.

UV ?= uv
PORT ?= 8000
BENCH_ARGS ?=

.PHONY: setup lint format test bench bench-quick gate train serve determinism docker-build clean

setup:            ## Install the locked environment (runtime + dev)
	$(UV) sync --all-groups

lint:             ## Ruff lint and format check
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

format:           ## Apply ruff formatting and safe fixes
	$(UV) run ruff check --fix src tests
	$(UV) run ruff format src tests

test:             ## Run the test suite
	$(UV) run pytest -q

bench:            ## Full benchmark: all policies, all scenarios, 30 seeds; writes benchmarks/results.json
	$(UV) run python -m dispatch.bench --seeds 30 --jobs 3 $(BENCH_ARGS)
	$(UV) run python -m dispatch.bench.gate

bench-quick:      ## CI benchmark: 6 seeds, two scenarios, then the quality gate
	$(UV) run python -m dispatch.bench --quick --jobs 2 $(BENCH_ARGS)
	$(UV) run python -m dispatch.bench.gate

gate:             ## Re-check benchmarks/results.json against benchmarks/thresholds.json
	$(UV) run python -m dispatch.bench.gate

train:            ## Retrain the committed PPO checkpoint (exact command; about four minutes on a laptop CPU)
	$(UV) run python -m dispatch.train.ppo_train --updates 400 --episodes-per-update 8 --workers 2 \
		--entropy-coef 0.002 --gamma 0.99 --lr 0.0003 --prior-scale 8 --learn-prior false --max-minutes 4.5

determinism:      ## Determinism gate for every policy on the baseline scenario
	for p in nearest greedy local_search ortools ppo; do $(UV) run python -m dispatch.eval.determinism baseline $$p 1000 || exit 1; done

serve:            ## Run the API and dashboard on $(PORT)
	$(UV) run uvicorn dispatch.api.app:app --host 127.0.0.1 --port $(PORT)

docker-build:     ## Build the container image
	docker build -t dispatch:latest .

clean:            ## Remove caches and build artefacts (keeps checkpoints and benchmark results)
	rm -rf .pytest_cache .ruff_cache .hypothesis build dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
