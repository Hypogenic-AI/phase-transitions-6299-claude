# Resources Catalog

## Summary
This document catalogs all resources gathered for the research project on Phase Transitions in Adversarial Prompt Robustness. The research investigates whether adversarial prompt robustness exhibits sharp phase transitions at critical ratios of adversarial tokens to total context length.

## Papers
Total papers downloaded: 22

| # | Title | Authors | Year | File | Key Info |
|---|-------|---------|------|------|----------|
| 1 | Universal and Transferable Adversarial Attacks | Zou et al. | 2023 | papers/zou2023_*.pdf | GCG attack (baseline) |
| 2 | Mask-GCG: Token Necessity in Adversarial Suffixes | Mu et al. | 2025 | papers/mask_gcg_*.pdf | 83% tokens are high-impact |
| 3 | Beyond Suffixes: Token Position in GCG | Eddoubi et al. | 2026 | papers/beyond_suffixes_*.pdf | Position matters for ASR |
| 4 | AmpleGCG: Generative Adversarial Suffixes | Liao & Sun | 2024 | papers/amplegcg_*.pdf | Generative suffix approach |
| 5 | Faster-GCG | Li et al. | 2024 | papers/faster_gcg_*.pdf | Efficient GCG variant |
| 6 | Resurgence of GCG Attacks | - | 2025 | papers/resurgence_gcg_*.pdf | Updated GCG analysis |
| 7 | Jailbreak Attacks & Defenses Survey | Xu et al. | 2024 | papers/jailbreak_attacks_*.pdf | Comprehensive taxonomy |
| 8 | Comprehensive Study: Jailbreak Attack vs Defense | Jin et al. | 2024 | papers/comprehensive_study_*.pdf | Systematic comparison |
| 9 | JailbreakBench | Chao et al. | 2024 | papers/jailbreakbench_*.pdf | Standardized benchmark |
| 10 | Gradient Cuff: Detecting Jailbreak | Hu et al. | 2024 | papers/gradient_cuff_*.pdf | Gradient-based detection |
| 11 | StruQ: Defending Prompt Injection | - | 2024 | papers/struq_*.pdf | Structured defense |
| 12 | Automatic Universal Prompt Injection | - | 2024 | papers/automatic_universal_*.pdf | Universal attacks |
| 13 | Formalizing Prompt Injection | - | 2023 | papers/formalizing_*.pdf | Formal framework |
| 14 | **Short-length AT for Long-length Jailbreaks** | **Fu et al.** | **2025** | **papers/short_length_*.pdf** | **√M scaling law (KEY)** |
| 15 | **Many-shot Jailbreaking** | **Anil et al.** | **2024** | **papers/many_shot_*.pdf** | **Power law scaling (KEY)** |
| 16 | PromptRobust | Zhu et al. | 2023 | papers/promptrobust_*.pdf | Robustness benchmark |
| 17 | Certifying LLM Safety | Kumar et al. | 2023 | papers/certifying_*.pdf | Certified safety |
| 18 | Grokking as Phase Transition | Levi et al. | 2023 | papers/grokking_first_*.pdf | Phase transition theory |
| 19 | Grokking: Emergent Phase Transition | Varma et al. | 2024 | papers/grokking_emergent_*.pdf | Info-theoretic view |
| 20 | Latent Adversarial Training | Casper et al. | 2024 | papers/latent_adversarial_*.pdf | Latent space AT |
| 21 | SafeInfer | - | 2024 | papers/safeinfer_*.pdf | Context-adaptive safety |
| 22 | Adversarial Robustness Prompt Few-Shot | - | 2023 | papers/adversarial_robustness_*.pdf | Few-shot robustness |

See papers/README.md for detailed descriptions.

## Datasets
Total datasets downloaded: 3

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| AdvBench | llm-attacks repo | 520 behaviors | Jailbreak evaluation | datasets/advbench/ | Standard benchmark |
| HarmBench | adv-icl repo | 320 test + 100 train | Jailbreak evaluation + AT | datasets/harmbench/ | Categorized behaviors |
| JailbreakBench | HuggingFace | 100 harmful + 100 benign | Balanced jailbreak eval | datasets/jailbreakbench/ | With benign controls |

See datasets/README.md for detailed descriptions and download instructions.

## Code Repositories
Total repositories cloned: 4

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| llm-attacks | github.com/llm-attacks/llm-attacks | GCG attack baseline | code/llm-attacks/ | Foundational attack code |
| adv-icl | github.com/fshp971/adv-icl | √M scaling law AT | code/adv-icl/ | **Most relevant codebase** |
| Mask-GCG | github.com/Junjie-Mu/Mask-GCG | Token importance analysis | code/mask-gcg/ | Token masking approach |
| TAP | github.com/RICommunity/TAP | Black-box attack | code/tap/ | Tree-based attack |

See code/README.md for detailed descriptions.

## Resource Gathering Notes

### Search Strategy
1. Started with arXiv API searches across 6 query variations (adversarial prompt robustness, jailbreak attacks, phase transitions, prompt injection, red teaming, GCG attacks)
2. Supplemented with web searches for more recent and specific papers
3. Found 85+ candidate papers via arXiv, filtered to 22 most relevant
4. Deep-read 4 key papers using PDF chunker (Mask-GCG, Beyond Suffixes, Many-shot Jailbreaking, Short-length AT)

### Selection Criteria
- Papers studying adversarial token density/ratio effects on robustness
- Papers demonstrating power-law or phase-transition-like behavior
- Papers with available code and standard datasets
- Papers from 2023-2026 for state-of-the-art coverage
- Foundational papers (GCG, many-shot jailbreaking) for baseline understanding

### Key Insights from Literature
1. **Power law scaling is confirmed**: MSJ effectiveness follows NLL = C·n^(-α) + K (Anil et al., 2024)
2. **√M ratio governs robustness**: ASR depends on Θ(√M_test/M_train) (Fu et al., 2025)
3. **Token importance follows a hierarchy**: ~83% of tokens are critical, ~17% redundant (Mu et al., 2025)
4. **Position matters**: Prefix vs suffix placement changes ASR by up to 49% (Eddoubi et al., 2026)
5. **Alignment doesn't change the exponent**: SL/RL only shift the intercept of power laws (Anil et al., 2024)

### Gaps
- No paper explicitly studies phase transitions as a function of adversarial token DENSITY (ratio to total context)
- The √M scaling (Fu et al.) and power law (Anil et al.) have not been unified into a single phase transition framework
- Critical exponents and universality classes have not been characterized

## Recommendations for Experiment Design

### 1. Primary Dataset
**AdvBench** (520 behaviors) - standard benchmark enabling comparison with all prior work. Supplement with **HarmBench** test set for broader coverage.

### 2. Baseline Methods
- **GCG attack** with suffix lengths {5, 10, 20, 30, 40, 50, 60, 80, 100, 120}
- **Many-shot jailbreaking** with shots {2, 4, 8, 16, 32, 64, 128, 256}
- Compute adversarial token density ratio = adversarial_tokens / total_context_tokens

### 3. Evaluation Metrics
- **ASR** (primary): measured via keyword detection and/or LLM judge
- **NLL of harmful response**: for fine-grained phase transition detection
- **Perplexity of adversarial content**: for detection threshold analysis

### 4. Code to Adapt/Reuse
- **code/adv-icl/**: Adapt the adversarial training pipeline to systematically vary M_train and M_test
- **code/llm-attacks/**: Use GCG implementation as the attack backbone
- Create custom scripts to:
  - Vary adversarial token density (0% to 50% of total context)
  - Fit logistic/sigmoid curves to identify critical thresholds
  - Compute critical exponents for the phase transition
  - Test universality across models (Llama-2, Vicuna, Mistral, etc.)

### 5. Experimental Design
1. **Phase 1**: Measure ASR as a function of adversarial token ratio across multiple models
2. **Phase 2**: Fit phase transition models (sigmoid, power law) to identify critical thresholds
3. **Phase 3**: Test if critical thresholds are universal across models or model-dependent
4. **Phase 4**: Analyze how defenses (AT, perplexity filtering) shift the critical threshold
