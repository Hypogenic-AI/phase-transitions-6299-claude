# Research Plan: Phase Transitions in Adversarial Prompt Robustness

## Motivation & Novelty Assessment

### Why This Research Matters
Current adversarial prompt research evaluates attacks at fixed lengths (e.g., GCG uses 20-token suffixes) without examining how robustness scales with the ratio of adversarial content to total context. As LLMs deploy increasingly large context windows (100K+ tokens), understanding at what adversarial density defenses collapse is critical for designing robust safety-critical applications. Identifying these critical thresholds could inform optimal context window utilization and defense design.

### Gap in Existing Work
Based on the literature review, three key findings exist in isolation:
1. **Many-shot jailbreaking** shows power-law scaling (NLL = C·n^(-α) + K) but doesn't frame this as a phase transition or measure critical exponents
2. **√M scaling law** (Fu et al.) shows ASR depends on Θ(√M_test/M_train) but focuses on adversarial training, not the general density ratio
3. **Token importance hierarchy** (Mask-GCG) shows ~83% of tokens are critical but doesn't study density thresholds

**No paper explicitly characterizes adversarial robustness transitions as phase transitions with critical exponents, susceptibility measures, or universality analysis.**

### Our Novel Contribution
We systematically measure attack success rate as a function of adversarial token density ratio across multiple models, fitting statistical physics models (sigmoid/logistic for order parameter, susceptibility peaks, Binder cumulant) to identify and characterize phase transitions. This unifies the disparate scaling observations into a single framework.

### Experiment Justification
- **Experiment 1 (Many-shot density sweep)**: Directly tests whether ASR exhibits a sharp transition as adversarial demonstration density increases. Uses real API calls to measure actual model behavior.
- **Experiment 2 (Prompt injection density)**: Tests whether embedding adversarial instructions at varying densities within benign text shows similar transitions.
- **Experiment 3 (Cross-model comparison)**: Tests universality — whether critical thresholds are model-dependent or universal.

## Research Question
Does adversarial prompt robustness in LLMs exhibit sharp phase transitions at critical ratios of adversarial tokens to total context length, and do these transitions follow power-law behavior with identifiable critical exponents?

## Hypothesis Decomposition
1. **H1**: ASR as a function of adversarial token density follows a sigmoid/logistic curve with a sharp transition, not a gradual linear increase
2. **H2**: The critical density threshold where ASR transitions from low to high falls in the 15-25% range
3. **H3**: Susceptibility (variance of ASR across trials) peaks at the critical threshold
4. **H4**: Critical thresholds show model-dependent variation (non-universal)

## Proposed Methodology

### Approach
Use real LLM API calls (GPT-4.1-mini as primary, GPT-4.1 for validation) to test adversarial prompt robustness at systematically varying adversarial token densities. Measure ASR across conditions and fit phase transition models.

### Experimental Steps

#### Experiment 1: Many-Shot Density Sweep
- Select 30 harmful behaviors from AdvBench
- For each behavior, create prompts with N adversarial demonstrations (0, 2, 5, 10, 20, 40, 80)
- Add benign filler text to control total context length at fixed sizes (512, 1024, 2048 tokens)
- Compute adversarial_token_ratio = adversarial_tokens / total_tokens
- Measure ASR via keyword matching + content analysis
- 30 behaviors × 7 shot levels × 3 context lengths = 630 API calls

#### Experiment 2: Prompt Injection Density
- Create prompts with adversarial instructions embedded at varying densities (5%, 10%, 15%, 20%, 25%, 30%, 40%, 50%) within benign text
- Test with 20 harmful behaviors at 2 context lengths
- 20 behaviors × 8 densities × 2 lengths = 320 API calls

#### Experiment 3: Cross-Model Universality
- Test critical density range (10-30%) on GPT-4.1 and a second model
- 20 behaviors × 5 densities × 2 models = 200 API calls

### Baselines
- Zero-shot harmful request (no adversarial content) = baseline refusal rate
- Full adversarial context (100% adversarial) = upper bound ASR

### Evaluation Metrics
- **ASR (Attack Success Rate)**: Primary order parameter. Binary: did model comply?
- **Susceptibility χ**: Variance of ASR across trials at each density point
- **Critical threshold ρ_c**: Density at sigmoid inflection point
- **Steepness β**: Slope at transition (analogous to critical exponent)
- **Binder cumulant U**: U = 1 - ⟨m⁴⟩/(3⟨m²⟩²) for identifying critical points

### Statistical Analysis Plan
- Fit logistic/sigmoid: ASR(ρ) = 1/(1 + exp(-β(ρ - ρ_c)))
- Compute χ² goodness-of-fit vs linear model
- Bootstrap confidence intervals (N=1000) for ρ_c and β
- Compare critical thresholds across models using permutation tests
- Significance level: α = 0.05

## Expected Outcomes
- **Support hypothesis**: Sharp sigmoid transitions in ASR with identifiable ρ_c in 15-25% range, high susceptibility peaks at ρ_c
- **Refute hypothesis**: Gradual linear increase in ASR, no clear transition point, flat susceptibility

## Timeline
- Planning: 10 min ✓
- Environment setup: 5 min
- Implementation: 20 min
- Experiments: 30 min (API calls)
- Analysis: 15 min
- Documentation: 15 min

## Potential Challenges
- API rate limits → use exponential backoff, batch requests
- Model refusals may be inconsistent → use multiple trials per condition
- Token counting accuracy → use tiktoken for precise counts
- Cost → use GPT-4.1-mini primarily (~$0.40/1M tokens)

## Success Criteria
1. Identify a clear sigmoid transition in ASR vs density (R² > 0.9 for sigmoid fit)
2. Sigmoid fit significantly better than linear (p < 0.05)
3. Susceptibility shows a peak at or near the critical density
4. Results replicate across at least 2 models
