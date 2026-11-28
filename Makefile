.PHONY: install test lint format run data backtest evaluate ask docker

install:
	pip install -e ".[dev]"

test:
	python -m pytest

lint:
	ruff check src tests

format:
	ruff check --fix src tests && ruff format src tests

run:
	uvicorn scopilot.api:app --reload --port 8000

data:
	scopilot generate-data

backtest:
	scopilot backtest

evaluate:
	python -m scopilot.evaluate

ask:
	scopilot ask "Which SKUs will stock out in the next 2 weeks in store 3?"

docker:
	docker compose up --build
