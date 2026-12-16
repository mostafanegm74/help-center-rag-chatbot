.PHONY: install index api ui test eval

install:
	pip install -r requirements.txt

index:
	PYTHONPATH=src python -m rag.cli build

api:
	uvicorn rag.api:app --app-dir src --reload

ui:
	streamlit run app/streamlit_app.py

test:
	pytest -q

eval:
	python scripts/evaluate.py --split dev
	python scripts/evaluate.py --split test
