include .env

.PHONY: install install_dev requirements models databases raw_data sample llm_graphs classifier soapgraph_graph notes \
	qa_evaluation pairwise_evaluation judge_agreement reports report notebook lint format pre_commit clean help

PROJECT_NAME = soapgraph
PYTHON_VERSION = 3
PYTHON_INTERPRETER = python3.12
# pyproject.toml pins requires-python to >=3.10,<3.13 (scikit-learn==1.6.1 ships no wheels for newer Pythons)
UV_PYTHON = 3.12
VENV = .venv
BIN=$(VENV)/bin
UV_AVAILABLE = $(shell command -v uv >/dev/null 2>&1 && echo yes || echo no)
ifeq ($(OS), Windows_NT)
	BIN=$(VENV)/Scripts
	PYTHON_INTERPRETER=python$(PYTHON_VERSION)
endif

RUNNER_BIN = $(BIN)/python
SHELL_BIN = $(BIN)/
ifeq ($(UV_AVAILABLE),yes)
	INSTALL_CMD = uv pip install --python $(BIN)/python
else
	INSTALL_CMD = $(BIN)/python -m pip install
endif
# A venv synced from another machine keeps interpreter symlinks and script shebangs pointing at that machine's
# paths: the directory exists, so make considers it up to date, yet nothing inside it runs. Force a rebuild then.
# Also rebuild a venv made with an interpreter outside the supported range (e.g. the system python3 being 3.14).
VENV_CHECK = $(BIN)/python -c "import sys; sys.exit(not (3, 10) <= sys.version_info[:2] < (3, 13))"
VENV_OK = $(shell $(VENV_CHECK) >/dev/null 2>&1 && echo yes)
ifneq ($(VENV_OK),yes)
.PHONY: $(VENV)
endif

#################################################################################
# Setup
#################################################################################

$(VENV): requirements.txt requirements-dev.txt
	@if ! $(VENV_CHECK) >/dev/null 2>&1; then \
		echo "$(VENV) is missing, unusable on this machine or on an unsupported Python, recreating it"; \
		rm -rf $(VENV); \
	fi
ifeq ($(UV_AVAILABLE),yes)
	uv venv --allow-existing --python $(UV_PYTHON) $(VENV)
else
	$(PYTHON_INTERPRETER) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip setuptools wheel
endif
	@touch $(VENV)

## Install the project
install: $(VENV)
	@echo "Installing..."
ifeq ($(UV_AVAILABLE),yes)
	$(INSTALL_CMD) -e .
else
	$(INSTALL_CMD) -r requirements.txt -e .
endif

## Install the project with the development tools
install_dev: $(VENV)
	@echo "Installing development dependencies..."
ifeq ($(UV_AVAILABLE),yes)
	$(INSTALL_CMD) -e '.[dev]'
else
	$(INSTALL_CMD) -r requirements.txt -r requirements-dev.txt -e .
endif
	$(RUNNER_BIN) -m pre_commit uninstall
	$(RUNNER_BIN) -m pre_commit install

UV_EXPORT = uv export --quiet --format requirements-txt --no-hashes --no-annotate --no-header --no-emit-project

## Regenerate requirements*.txt from uv.lock (run after editing pyproject.toml)
requirements:
	$(UV_EXPORT) --no-dev -o requirements.txt
	$(UV_EXPORT) --extra dev -o requirements-dev.txt

EMBEDDING_MODEL_PATH ?= models/MedEmbed-large-v0.1
GLINER_MODEL_PATH ?= models/gliner2-large-v1
GLIREL_MODEL_PATH ?= models/glirel-large-v0
EMBEDDING_MODEL_REVISION ?= 963121bfb9c625475f65b08fb54990ce9c4e7a1a
GLINER_MODEL_REVISION ?= 6a498b5a28ec3908bbc5277aeb47d22bcfc02f33
GLIREL_MODEL_REVISION ?= 40a523e12a8432d6da364cf2a195a28755ff04d3

## Download GLiNER2, GLiREL and the embedding model
models: $(VENV)
	$(SHELL_BIN)hf download abhinand/MedEmbed-large-v0.1 --revision $(EMBEDDING_MODEL_REVISION) --local-dir $(EMBEDDING_MODEL_PATH)
	$(SHELL_BIN)hf download fastino/gliner2-large-v1 --revision $(GLINER_MODEL_REVISION) --local-dir $(GLINER_MODEL_PATH)
	$(SHELL_BIN)hf download jackboyla/glirel-large-v0 --revision $(GLIREL_MODEL_REVISION) --local-dir $(GLIREL_MODEL_PATH)

## Start the three Neo4j databases
databases:
	docker compose up -d --wait

#################################################################################
# Data and graphs
#################################################################################

## Download MIMIC-IV from PhysioNet
raw_data: $(VENV)
	$(RUNNER_BIN) -m soapgraph.data.mimic.raw_data

## Draw the stratified sample of admissions
sample: $(VENV)
	$(RUNNER_BIN) -m soapgraph.data.interim.interim_dataset

## Build the two graphs that need an LLM, and the reference questions
llm_graphs: $(VENV) databases
	$(RUNNER_BIN) -m soapgraph.data.mimic.notes_dataset

## Build the MedSecId corpus, then train and evaluate the section classifier
classifier: $(VENV)
	$(RUNNER_BIN) -m soapgraph.modeling.section_classifier.run corpus
	$(RUNNER_BIN) -m soapgraph.modeling.section_classifier.run train
	$(RUNNER_BIN) -m soapgraph.modeling.section_classifier.run zero-shot
	$(RUNNER_BIN) -m soapgraph.modeling.section_classifier.run profile

## Type the discharge notes with the classifier and build the SOAPGraph graph
soapgraph_graph: $(VENV) databases
	$(RUNNER_BIN) -m soapgraph.data.mimic.medsecid_dataset

#################################################################################
# Notes and evaluation
#################################################################################

# Empty means everything the dissertation reports. To run less:
#   make notes PIPELINES="soapgraph per-section" MODELS="mediphi_3_8b"
#   make pairwise_evaluation PAIRS="per-section,soapgraph"
PIPELINES ?=
MODELS ?=
PAIRS ?=
PIPELINE_FLAGS = $(foreach name,$(PIPELINES),--pipelines $(name))
MODEL_FLAGS = $(foreach name,$(MODELS),--models $(name))
PAIR_FLAGS = $(foreach pair,$(PAIRS),--pairs $(pair))

## Generate the SOAP notes and their questions (PIPELINES, MODELS)
notes: $(VENV) databases
	$(RUNNER_BIN) -m soapgraph.results.notes $(PIPELINE_FLAGS) $(MODEL_FLAGS)

## Score the notes with the QA protocol (PIPELINES, MODELS)
qa_evaluation: $(VENV)
	$(RUNNER_BIN) -m soapgraph.results.questions_evaluations $(PIPELINE_FLAGS) $(MODEL_FLAGS)

## Compare the notes in pairs with the LLM judge (PAIRS, MODELS)
pairwise_evaluation: $(VENV)
	$(RUNNER_BIN) -m soapgraph.results.pairwise_evaluations $(PAIR_FLAGS) $(MODEL_FLAGS)

## Run the panel of judges on the agreement sample
judge_agreement: $(VENV)
	$(RUNNER_BIN) -m soapgraph.results.agreement_analysis

#################################################################################
# Analysis
#################################################################################

NOTEBOOK_DIR = notebooks
NOTEBOOK_TIMEOUT ?= 3600

# The order is load bearing, and it is not the numbering. 01 writes interim/analysis/
# admission_frame.parquet, which 02, 04 and 05 all read for `status` and `res_length`; 04 writes
# interim/analysis/selected_judge.json and judge_reliability_intervals.parquet, which both 03 and 05
# read -- so 04 runs ahead of 03. Running them out of order silently analyses a stale frame.
ANALYSIS_NOTEBOOKS = \
	01-cohort-and-sampling \
	02-automated-qa-evaluation \
	06-ablations \
	04-judge-panel \
	03-human-evaluations \
	05-pairwise-results \
	08-section-classifier

## Re-run every analysis notebook in order and regenerate reports/tables
reports: $(VENV)
	@echo "Regenerating reports/tables — this executes every notebook and can take more than an hour"
	@mkdir -p reports/tables reports/img
	@for notebook in $(ANALYSIS_NOTEBOOKS); do \
		echo "  --> $$notebook"; \
		$(SHELL_BIN)jupyter nbconvert --to notebook --execute --inplace \
			--ExecutePreprocessor.timeout=$(NOTEBOOK_TIMEOUT) \
			$(NOTEBOOK_DIR)/$$notebook.ipynb \
			|| { echo "FAILED: $$notebook — reports/tables is now half updated"; exit 1; }; \
	done

## Re-run one notebook: make report NOTEBOOK=02-automated-qa-evaluation
report: $(VENV)
	@test -n "$(NOTEBOOK)" || { echo "Usage: make report NOTEBOOK=<name>"; \
		echo "Available: $(ANALYSIS_NOTEBOOKS)"; exit 1; }
	@test -f $(NOTEBOOK_DIR)/$(NOTEBOOK).ipynb || { echo "No such notebook: $(NOTEBOOK_DIR)/$(NOTEBOOK).ipynb"; exit 1; }
	$(SHELL_BIN)jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=$(NOTEBOOK_TIMEOUT) $(NOTEBOOK_DIR)/$(NOTEBOOK).ipynb

## Open the notebooks in JupyterLab
notebook: $(VENV)
	$(SHELL_BIN)jupyter-lab ./notebooks

#################################################################################
# Development
#################################################################################

## Check the code with flake8 and pylint
lint:
	$(RUNNER_BIN) -m flake8 soapgraph
	$(RUNNER_BIN) -m pylint --rcfile=pyproject.toml --output-format=colorized soapgraph

## Format the code with isort and black
format:
	$(RUNNER_BIN) -m isort --profile black soapgraph
	$(RUNNER_BIN) -m black --config=pyproject.toml soapgraph

## Run the pre-commit hooks on every file
pre_commit:
	$(RUNNER_BIN) -m pre_commit run --all-files

## Delete caches and build files
clean:
	find . -type d -name "__pycache__" -not -path "./$(VENV)/*" -prune -exec rm -rf {} +
	find . -type d -name "*.egg-info" -not -path "./$(VENV)/*" -prune -exec rm -rf {} +
	rm -rf .pytest_cache build dist

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = sys.stdin.read(); \
matches = re.findall(r'\n## (.*)\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:22}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

## List these commands
help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(firstword $(MAKEFILE_LIST))
