PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,$(if $(wildcard .venv/bin/python),.venv/bin/python,python3))
export PYTHONPATH := .

.PHONY: setup db-up ingest run api test eval lint

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements-dev.txt
	ollama pull llama3.1:8b
	ollama pull nomic-embed-text
	@test -f .env || cp .env.example .env

db-up:
	docker compose up -d --wait db

ingest:
	$(PYTHON) scripts/ingest.py

run:
	$(PYTHON) -m streamlit run src/chat_ui.py

api:
	$(PYTHON) -m uvicorn src.api.main:app --reload --port 8000

test:
	$(PYTHON) -m pytest -q

eval:
	$(PYTHON) eval/run_eval.py
	$(PYTHON) eval/injection/run_injection_eval.py

lint:
	$(PYTHON) -m ruff check .
