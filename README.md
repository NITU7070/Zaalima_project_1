# Project 1: Causal Inference & Synthetic Control Engine for Algorithmic Pricing
Batch 21.1 | Project Group 9 | Zaalima Development Pvt. Ltd

## Overview
Traditional A/B testing falls short in interconnected marketplaces due to network spillover effects. This project implements a complete causal inference engine combining **Synthetic Control Methods (SCM)** and **Double Machine Learning (DML)** to estimate the true revenue lift of algorithmic pricing changes.

## Project Structure
```text
Zaalima_project_1/
├── app.py                  # Interactive Streamlit dashboard (What-If simulator & diagnostics)
├── run_pipeline.py         # End-to-end CLI pipeline runner
├── requirements.txt        # Python dependencies
├── reports/
│   └── executive_causal_report.md
├── src/
│   ├── __init__.py
│   ├── config.py           # CausalConfig dataclass & defaults
│   ├── data_loader.py      # Market panel telemetry generator, CSV loader, pre/post splitter
│   ├── dag.py              # Causal DAG builder, cycle validation, Graphviz DOT & optional DoWhy
│   ├── synthetic_control.py# Constrained convex Synthetic Control optimization & MSPE
│   ├── dml.py              # Cross-fitted Double Machine Learning (ATE, CATE, CV metrics)
│   ├── sensitivity.py      # Placebo-in-space, placebo-in-time, LOO, and OVB sensitivity
│   └── reporting.py        # Executive causal analysis report generator
└── tests/
    └── test_engine.py      # Unit tests for all causal modules
```

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the End-to-End Pipeline & Generate Executive Report
```bash
python run_pipeline.py
```

### 3. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

### 4. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```
