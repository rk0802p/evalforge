.PHONY: install lint typecheck test check run-eval heldout

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check app evals tests

typecheck:
	mypy app evals tests

test:
	pytest

check: lint typecheck test

run-eval:
	python -m evals.runner --config configs/default.yaml --dataset evals/datasets/fastapi_qa_dev.jsonl

heldout:
	pytest tests/test_heldout.py -v -s
