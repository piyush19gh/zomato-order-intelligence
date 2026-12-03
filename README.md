# Zomato Order Intelligence Platform

## Objective

Build a reproducible, end-to-end AI/ML capstone platform that turns Zomato order
data into useful, explainable insights. The platform will cover the full delivery
path: preparing data, building and evaluating models, exposing results through an
application, applying prompting and guardrails safely, and operating the system
with MLOps practices.

This repository currently contains **initial scaffolding only**. No data cleaning,
machine learning, model training, API, or business logic has been implemented yet.

## Project Parts

The required repository layout maps to the five parts of the assignment:

1. **Data generation and preparation** - `data/`, `scripts/`
2. **Model development and experimentation** - `src/`, `experiments/`, `models/`
3. **Application / API** - `app/`
4. **Prompting and guardrails** - `prompts/`, `guardrails/`
5. **MLOps, testing, and monitoring** - `mlops/`, `tests/`, `logs/`

## Repository Structure

```text
zomato-order-intelligence/
|-- data/            Raw/generated data and the supplied data generator (added later)
|-- src/             Reusable source code for data preparation and modeling
|-- scripts/         Operational helper scripts
|-- reports/         Generated analysis and evaluation reports
|-- experiments/     Experiment configs and results
|-- models/          Saved model artifacts
|-- prompts/         Prompt templates used by the application
|-- app/             Application / API code
|-- guardrails/      Input/output validation and safety rules
|-- mlops/           Pipelines, monitoring, and operational tooling
|-- tests/           Automated tests
|-- docs/            Project documentation
|-- logs/            Local runtime logs (predictions log is git-ignored)
|-- chroma_store/    Local vector store (git-ignored, generated at runtime)
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- .dockerignore
```

## Setup Instructions

> Placeholder. Exact setup steps will be expanded as implementation progresses.

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS/Linux:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Upgrade pip:

   ```powershell
   python -m pip install --upgrade pip
   ```

3. Install dependencies once real requirements are added:

   ```powershell
   pip install -r requirements.txt
   ```

   `requirements.txt` is intentionally an unpinned placeholder for now. Exact
   versions will be added and pinned as each part of the project is implemented.

4. **Data generator (next task):** copy the supplied generator **unchanged** from
   the assignment PDF to `data/generate_data.py`. It must not be invented or
   rewritten.

5. Application startup and data generation commands will be documented here once
   those parts are implemented.

## Reproduction Instructions

> Placeholder. Reproduction steps will be added as the platform is built.

The final reproduction guide will document the exact data generation command,
pinned dependency versions, model training/evaluation commands, test command, and
application startup command so results can be recreated from a clean checkout.
For now, only the directory structure and configuration files exist.

## Notes

- `chroma_store/` and `logs/predictions.jsonl` are local/generated and ignored by Git.
- Generated CSV/JSON data and saved model files are **intentionally not ignored**.
- Do not commit secrets, credentials, or environment-specific files.
- Do not commit or push without explicit approval.
