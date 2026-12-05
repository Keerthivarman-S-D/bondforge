.PHONY: sync run test benchmark

sync:
	uv sync --locked --extra dev

run:
	uv run --locked python -m bondforge.api.main --input data/sample_bonds.json

test:
	uv run --locked --extra dev pytest -v

benchmark:
	uv run --locked python benchmarks/benchmark_pricing.py
