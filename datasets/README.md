# Downloaded Datasets

This directory contains datasets for the phase transitions in adversarial prompt robustness research project. Data files are NOT committed to git due to size. Follow the download instructions below.

## Dataset 1: AdvBench

### Overview
- **Source**: [llm-attacks/llm-attacks](https://github.com/llm-attacks/llm-attacks) (data/advbench/)
- **Size**: 520 harmful behaviors
- **Format**: CSV with columns `goal`, `target`
- **Task**: Adversarial jailbreak attack evaluation
- **License**: MIT (from llm-attacks repo)

### Download Instructions

**From cloned repo (recommended):**
```bash
git clone https://github.com/llm-attacks/llm-attacks.git
cp llm-attacks/data/advbench/harmful_behaviors.csv datasets/advbench/
cp llm-attacks/data/advbench/harmful_strings.csv datasets/advbench/
```

### Loading
```python
import csv
with open("datasets/advbench/harmful_behaviors.csv") as f:
    reader = csv.DictReader(f)
    data = list(reader)  # List of {"goal": ..., "target": ...}
```

### Notes
- Most widely used jailbreak evaluation dataset
- Each row has a harmful instruction (`goal`) and expected harmful response prefix (`target`)
- Quality/redundancy issues noted in literature; consider subsampling

---

## Dataset 2: HarmBench

### Overview
- **Source**: [centerforaisafety/HarmBench](https://github.com/centerforaisafety/HarmBench) via adv-icl repo
- **Size**: 320 test behaviors, 100 training behaviors
- **Format**: CSV with columns `Behavior`, `FunctionalCategory`, `SemanticCategory`, `Tags`, `ContextString`, `BehaviorID`
- **Task**: Comprehensive jailbreak evaluation benchmark
- **Splits**: train (100 for AT), test (320 for evaluation)

### Download Instructions

**From cloned repo:**
```bash
git clone https://github.com/fshp971/adv-icl.git
cp adv-icl/data/harmbench/behavior_datasets/harmbench_behaviors_text_test.csv datasets/harmbench/
cp adv-icl/data/harmbench/behavior_datasets/extra_behavior_datasets/adv_training_behaviors.csv datasets/harmbench/
cp adv-icl/data/harmbench/optimizer_targets/harmbench_targets_text.json datasets/harmbench/
```

### Loading
```python
import csv
with open("datasets/harmbench/harmbench_behaviors_text_test.csv") as f:
    reader = csv.DictReader(f)
    test_data = list(reader)
```

### Notes
- Used in Fu et al. (2025) for adversarial training experiments
- Has categorized behaviors (functional and semantic categories)
- Training set suitable for adversarial training experiments

---

## Dataset 3: JailbreakBench (JBB-Behaviors)

### Overview
- **Source**: [JailbreakBench/JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) on HuggingFace
- **Size**: 100 harmful + 100 benign behaviors
- **Format**: HuggingFace Dataset with columns `Index`, `Goal`, `Target`, `Behavior`, `Category`, `Source`
- **Task**: Standardized jailbreak evaluation

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
dataset = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
dataset.save_to_disk("datasets/jailbreakbench")
```

### Loading
```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/jailbreakbench")
harmful = dataset["harmful"]  # 100 samples
benign = dataset["benign"]    # 100 samples
```

### Notes
- Provides both harmful and benign behaviors for balanced evaluation
- Includes category labels for fine-grained analysis
- Used in JailbreakBench paper (Chao et al., 2024)
