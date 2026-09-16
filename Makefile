.PHONY: test lint deploy-check
test:
	uv run pytest
lint:
	uv run ruff check .
deploy-check:
	uv run python scripts/deploy_check.py
