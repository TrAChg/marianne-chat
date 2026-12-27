UV ?= uv

.PHONY: help install dev-backend dev-frontend test lint repo-map docker-up

help:
	@echo "Available targets:"
	@echo "  make install       Install backend (uv) and frontend (npm) dependencies"
	@echo "  make dev-backend   Run FastAPI backend with reload on http://127.0.0.1:8000"
	@echo "  make dev-frontend  Run Vite frontend dev server on http://localhost:5173"
	@echo "  make test          Run backend pytest and frontend Vitest suites"
	@echo "  make lint          Run repo-map check, ruff, mypy, import-linter, tsc, and ESLint"
	@echo "  make repo-map      Regenerate docs/repo-map.md from AST"
	@echo "  make docker-up     Build and start the full stack with Docker Compose"

install:
	cd backend && $(UV) sync --extra dev --locked
	cd frontend && npm ci

dev-backend:
	cd backend && $(UV) run --frozen uvicorn app.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

test:
	cd backend && $(UV) run --extra dev --frozen pytest
	cd frontend && npm run test

lint:
	python3 scripts/gen_repo_map.py --check
	cd backend && $(UV) run --extra dev --frozen ruff format --check app tests ../scripts && $(UV) run --extra dev --frozen ruff check app tests ../scripts && $(UV) run --extra dev --frozen mypy app && $(UV) run --extra dev --frozen lint-imports
	cd frontend && npm run typecheck && npm run lint

repo-map:
	python3 scripts/gen_repo_map.py

docker-up:
	docker compose up --build
