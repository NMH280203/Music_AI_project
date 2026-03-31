.PHONY: venv install sample train run all docker-build docker-run

VENV_DIR=.venv
VENV_PY=$(VENV_DIR)/bin/python

venv:
	python3 -m venv $(VENV_DIR)
	$(VENV_PY) -m pip install --upgrade pip

install: venv
	$(VENV_PY) -m pip install -r requirements.txt

analyze: install
	$(VENV_PY) analyze_data.py --data-dir data --top-k 10

sample: install
	$(VENV_PY) -m app.sample_data

EPOCHS ?= 50
HIDDEN ?= 256
EMB ?= 128
BATCH ?= 32
SEQ ?= 32
LR ?= 0.001

train: install
	$(VENV_PY) train.py --epochs $(EPOCHS) --hidden-dim $(HIDDEN) --embedding-dim $(EMB) --batch-size $(BATCH) --seq-len $(SEQ) --lr $(LR)

run: install
	$(VENV_PY) -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

all: install
	$(VENV_PY) run_all.py --epochs 10 --host 127.0.0.1 --port 8000

docker-build:
	docker build -t ai-melody-generator .

docker-run:
	docker run -p 8000:8000 ai-melody-generator
