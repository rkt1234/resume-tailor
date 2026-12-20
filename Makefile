.PHONY: dev up down test lint fmt eval

dev:    ## run the API locally with auto-reload
	uv run uvicorn app.main:app --reload --port 8000

up:     ## run in docker
	docker compose up --build

down:
	docker compose down

lint:   ## ruff + format check + mypy
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy app

fmt:
	uv run ruff check --fix .
	uv run ruff format .

test:   ## all tests: fake LLM, no keys, no network
	uv run pytest -q

eval:   ## real-model eval run (costs money)
	uv run python evals/run_eval.py
