.PHONY: setup run test clean lint ingest query evaluate

setup:
	python -m pip install -r requirements.txt

run:
	python -m src.pipeline

test:
	python -m pytest tests/ -v

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff format src/ tests/

ingest:
	python -m src.ingest

query:
	python -m src.query

evaluate:
	python -m src.evaluate

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache chroma_data/ evaluation_results/
