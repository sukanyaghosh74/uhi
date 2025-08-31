.PHONY: help install install-dev run test lint format clean all docker-build docker-run

help: ## Show this help message
	@echo "UHI - Global Urban Heat Island Map"
	@echo "=================================="
	@echo ""
	@echo "Available commands:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install production dependencies
	poetry install --only main

install-dev: ## Install development dependencies
	poetry install

run: ## Run the API server
	poetry run uvicorn uhi.api.server:app --reload --port 8000

all: ## Run complete UHI pipeline
	poetry run uhi all

test: ## Run tests
	poetry run pytest -q

test-verbose: ## Run tests with verbose output
	poetry run pytest -v

lint: ## Run linting
	poetry run black --check src tests
	poetry run isort --check-only src tests
	poetry run flake8 src tests
	poetry run mypy src

format: ## Format code
	poetry run black src tests
	poetry run isort src tests

clean: ## Clean build artifacts
	rm -rf build/
	rm -rf dist/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf artifacts/
	rm -rf .cache/
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete

docker-build: ## Build Docker image
	docker build -t uhi:latest .

docker-run: ## Run Docker container
	docker run -p 8000:8000 uhi:latest

docker-compose-up: ## Start services with docker-compose
	docker-compose up -d

docker-compose-down: ## Stop services with docker-compose
	docker-compose down

fetch-data: ## Fetch data from GEE or local sources
	poetry run uhi fetch --mode local --aoi delhi

compute-uhi: ## Compute UHI from data
	poetry run uhi compute

train-model: ## Train UHI prediction model
	poetry run uhi train

predict-uhi: ## Predict UHI using trained model
	poetry run uhi predict

highway-uhi: ## Compute highway UHI
	poetry run uhi highway

export-cog: ## Export GeoTIFF to COG
	poetry run uhi export-cog --input artifacts/uhi/global_uhi_map.tif

serve-api: ## Serve the UHI API
	poetry run uhi serve

ci: ## Run CI checks
	poetry run black --check src tests
	poetry run isort --check-only src tests
	poetry run flake8 src tests
	poetry run mypy src
	poetry run pytest

pre-commit: ## Run pre-commit hooks
	poetry run pre-commit run --all-files

setup-dev: ## Setup development environment
	poetry install
	poetry run pre-commit install
	cp env.example .env

setup-prod: ## Setup production environment
	poetry install --only main
	cp env.example .env

# Documentation
docs: ## Build documentation
	poetry run mkdocs build

docs-serve: ## Serve documentation locally
	poetry run mkdocs serve

# Database
db-migrate: ## Run database migrations
	poetry run alembic upgrade head

db-rollback: ## Rollback database migrations
	poetry run alembic downgrade -1

# Monitoring
logs: ## Show application logs
	docker-compose logs -f

health: ## Check application health
	curl -f http://localhost:8000/ || echo "Application not responding"

# Deployment
deploy: ## Deploy to production
	@echo "Deploying to production..."
	# Add deployment steps here

rollback: ## Rollback deployment
	@echo "Rolling back deployment..."
	# Add rollback steps here
