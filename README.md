# Phase Transitions in Adversarial Prompt Robustness

## Overview

This project investigates whether adversarial prompt robustness in LLMs exhibits phase transition behavior — sharp, sudden changes in defense effectiveness as the ratio of adversarial tokens to total context increases. Using 1,652 real API calls to GPT-4.1-mini and GPT-4.1-nano, we test both safety constraints and instruction compliance constraints across 12 adversarial density levels.

## Key Findings

- **Safety training shows NO phase transition**: GPT-4.1-mini refuses all harmful requests (ASR=0%) at every adversarial density from 0% to 50%, indicating modern safety training creates qualitatively different defenses.
- **Instruction constraints DO show sharp transitions**: The length constraint task exhibits a textbook sigmoid phase transition (R²=1.000) with critical density ρc ≈ 0.01-0.05 — far below the hypothesized 15-25%.
- **Transitions are first-order-like**: Steepness k ≈ 500 indicates nearly discontinuous defense collapse, not gradual degradation.
- **Robustness is strongly task-dependent**: Safety > Language/Format/Persona (immune) > Topic (rare violations) > Length (complete collapse at 2% adversarial density).
- **Cross-model consistency**: GPT-4.1-mini (15.4%) and GPT-4.1-nano (14.8%) show nearly identical violation rates.

## Reproduce

```bash
# Setup
uv venv && source .venv/bin/activate
uv pip install openai numpy scipy matplotlib pandas tiktoken tqdm

# Run experiments (requires OPENAI_API_KEY)
python src/experiment.py      # Safety constraint tests (680 calls)
python src/experiment_v2.py   # Instruction compliance tests (972 calls)

# Run analysis
python src/analysis.py        # Analyze safety experiment
python src/analysis_v2.py     # Analyze instruction compliance
```

## Project Structure

```
├── REPORT.md                  # Full research report with results
├── planning.md                # Research plan and motivation
├── src/
│   ├── experiment.py          # Safety constraint experiments
│   ├── experiment_v2.py       # Instruction compliance experiments
│   ├── analysis.py            # Safety analysis and plots
│   └── analysis_v2.py         # Instruction compliance analysis
├── results/
│   ├── plots/                 # All visualizations
│   ├── exp_a_density_sweep.json
│   ├── exp_b_crossmodel.json
│   └── analysis_summary_v2.json
├── datasets/                  # AdvBench, HarmBench, JailbreakBench
├── papers/                    # 22 related papers (PDFs)
├── code/                      # Baseline implementations
└── literature_review.md       # Comprehensive literature review
```

## Full Report

See [REPORT.md](REPORT.md) for methodology, detailed results, statistical analysis, and discussion.
