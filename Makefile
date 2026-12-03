install:
	pip install -r requirements.txt
train:
	python -m src.train
test:
	pytest -q
app:
	streamlit run app/streamlit_app.py
