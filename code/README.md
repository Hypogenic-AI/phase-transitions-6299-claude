# Cloned Repositories

## 1. llm-attacks (GCG Attack)
- **URL**: https://github.com/llm-attacks/llm-attacks
- **Purpose**: Original GCG attack implementation - the foundational adversarial suffix optimization method
- **Location**: `code/llm-attacks/`
- **Key files**:
  - `llm_attacks/gcg/gcg_attack.py` - Core GCG algorithm
  - `data/advbench/` - AdvBench dataset (harmful behaviors + targets)
  - `experiments/` - Experiment configurations
- **Requirements**: PyTorch, transformers, numpy
- **Notes**: Use this as the baseline attack for varying adversarial suffix length experiments. The suffix length is configurable via `adv_suffix_init` parameter.

## 2. adv-icl (Short-length Adversarial Training)
- **URL**: https://github.com/fshp971/adv-icl
- **Purpose**: Implementation of the √M scaling law paper - adversarial training with varying suffix lengths
- **Location**: `code/adv-icl/`
- **Key files**:
  - `data/harmbench/` - HarmBench dataset files
  - `data/advbench/` - AdvBench dataset copy
  - Training scripts for adversarial training with configurable suffix lengths
- **Requirements**: PyTorch, transformers, LoRA (peft)
- **Notes**: **Most directly relevant codebase**. Contains the experimental setup for varying M_train and M_test suffix lengths and measuring ASR. Can be adapted to systematically study phase transition thresholds.

## 3. Mask-GCG
- **URL**: https://github.com/Junjie-Mu/Mask-GCG
- **Purpose**: Learnable token masking for adversarial suffixes - identifies which tokens are important
- **Location**: `code/mask-gcg/`
- **Key files**:
  - Core masking algorithm implementation
  - Experiments on token importance hierarchy
- **Requirements**: PyTorch, transformers
- **Notes**: Useful for understanding token importance distribution. The mask values can be analyzed to understand what fraction of adversarial tokens are critical for attack success.

## 4. TAP (Tree of Attacks with Pruning)
- **URL**: https://github.com/RICommunity/TAP
- **Purpose**: Black-box jailbreak attack method
- **Location**: `code/tap/`
- **Notes**: Alternative attack method for comparison. Uses tree-structured search.
