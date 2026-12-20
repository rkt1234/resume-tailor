.PHONY: dev up down test test-integration lint fmt eval migrate test-services

# Integration tests talk to the docker compose "test" profile (ports 55432 / 56379).
TEST_DATABASE_URL ?= postgresql+asyncpg://app:app@localhost:55432/tailor_test
TEST_REDIS_URL ?= redis://localhost:56379/0

dev:            ## run the API locally with reload (needs db + redis: `docker compose up -d db redis`)
	uv run uvicorn app.main:app --reload --port 8000

up:             ## full stack in docker
	docker compose up --build

down:
	docker compose down

lint:           ## ruff + format check + mypy
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy app

fmt:
	uv run ruff check --fix .
	uv run ruff format .

test:           ## unit tests (no keys, no network); integration tests skip if services are down
	uv run pytest -q

test-services:  ## start throwaway Postgres + Redis for integration tests
	docker compose --profile test up -d --wait db-test redis-test

test-integration: test-services
	TEST_DATABASE_URL=$(TEST_DATABASE_URL) TEST_REDIS_URL=$(TEST_REDIS_URL) uv run pytest -q

migrate:        ## apply Alembic migrations to DATABASE_URL
	uv run alembic upgrade head

eval:           ## real-model eval run (costs money; Phase 8)
	uv run python evals/run_eval.py
