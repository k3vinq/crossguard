# CrossGuard

CrossGuard is a research framework for **cross-chain smart contract vulnerability detection** under **scarce-label** conditions. It is motivated by the observation that many high-impact bridge and interoperability failures cannot be understood from single-chain syntax or rule templates alone; they require reasoning about **structural semantics**, **code intent**, and **protocol-aware interaction logic** across asynchronous message flows, validator assumptions, and state transitions.

The framework follows a **multi-modal few-shot learning** design. CrossGuard combines a **structural branch** based on **Code Property Graphs (CPGs)** and **GGNN-style graph propagation**, a **textual branch** based on **CodeBERT**, and an **interaction branch** centered on **typed cross-chain primitives** such as message verification, replay protection, lock–mint / burn–release flows, and governance constraints. These modalities are merged through **attention-based fusion** and classified with a **Prototypical Network**, enabling support/query episode training and prototype-based inference for rare or emerging vulnerability classes.

The implementation is guided by the accompanying CrossGuard research paper. At the same time, this repository should be understood as an evolving research artifact: some modules already follow the intended design closely, while others are still progressing from simplified prototypes toward full paper-level fidelity.

---



## Motivation

Cross-chain systems extend blockchain functionality by enabling assets, messages, and application state to move across heterogeneous networks. This interoperability comes with a qualitatively different attack surface from traditional single-chain smart contracts. Failures in bridges, messaging layers, or interoperability middleware often emerge not from isolated local bugs, but from errors in **message/state verification**, **trust delegation**, **nonce and replay handling**, **validator or quorum assumptions**, **governance controls**, and **protocol invariants** spanning multiple components.

This distinction matters for vulnerability detection. Classical analyzers are effective for many intra-chain issues such as reentrancy, unchecked calls, or arithmetic hazards, but they are not designed to reason about asynchronous inter-chain workflows, partial verification pipelines, or lock–mint and burn–release semantics. Likewise, token-only or text-only learning approaches may capture naming conventions and local intent, yet still miss whether a proof check truly guards a sensitive state mutation or whether privileged upgrade paths are protected by timelock or multisig mechanisms.

CrossGuard is designed around two practical constraints of this domain. First, **semantic complexity** is high: cross-chain exploits often depend on protocol-specific logic that is invisible to conventional single-chain reasoning. Second, **labeled data are scarce and imbalanced**: real cross-chain exploit corpora are much smaller than mainstream smart contract datasets, and new vulnerability classes may emerge with only a handful of known examples. These conditions motivate a model that is both **semantically grounded** and **data efficient**.

The central thesis of CrossGuard is that cross-chain vulnerabilities are best modeled through a **multi-modal representation**:

- **Structural semantics** expose control-flow, data-flow, call relations, guards, and state mutation dependencies.
- **Textual semantics** capture implementation intent, idiomatic code usage, and developer naming signals.
- **Interaction primitives** represent protocol-aware operations such as proof verification, nonce consumption, bridge transfers, validator checks, and governance constraints.

By fusing these modalities and training through **few-shot metric learning**, CrossGuard aims to generalize across protocols and rare exploit families while remaining interpretable enough to support auditing and analysis.

---

## Architecture

CrossGuard follows a multi-stage pipeline that transforms Solidity contracts into a fused embedding for few-shot classification.

```text
Raw Solidity Contracts
        |
        v
Preprocessing / Normalization
        |
        v
+---------------- Multi-Modal Feature Extraction ----------------+
|                                                                |
|  Structural Semantics      Textual Semantics   Interaction     |
|  (CPG + GGNN)              (CodeBERT)          Semantics       |
|                                              (typed primitives)|
+-----------------------+--------------------+-------------------+
                        |                    |
                        +---------+----------+
                                  |
                                  v
                    Attention-Based Multi-Modal Fusion
                                  |
                                  v
                     Prototypical Few-Shot Classifier
                                  |
                                  v
                  Cross-Chain Vulnerability Prediction
```

At a high level, the three branches play complementary roles:

- The **structural branch** captures graph-level program semantics such as guarded state updates, dependency paths, and control/data-flow patterns relevant to verification and authorization.
- The **textual branch** captures token-level and local semantic priors from Solidity code through **CodeBERT**, helping encode code intent, roles, and idiomatic usage.
- The **interaction branch** models protocol-aware cross-chain behavior through explicit primitives such as message dispatch/receive, proof verification, replay guards, lock–mint / burn–release workflows, and governance-sensitive operations.

The resulting embeddings are projected into a shared space and combined through **attention-based fusion**, allowing the relative importance of each modality to vary per sample. The fused representation is then passed to a **Prototypical Network** trained with support/query episodes, enabling prototype-based inference for scarce or emerging vulnerability classes.

---

## Repository Structure

The repository is organized as a research codebase for data preparation, feature extraction, fusion, few-shot learning, and evaluation.

```text
crossguard/
├── configs/                  # Configuration files for training and few-shot settings
├── data/                     # Raw datasets, processed artifacts, and caches
├── logs/                     # Training and execution logs
├── models/                   # Model checkpoints and pretrained assets
├── scripts/                  # Training and evaluation entry points
├── src/
│   ├── classification/       # Prototypical few-shot learning modules
│   ├── data_preparation/     # Cleaning, tokenization, and preprocessing
│   ├── evaluation/           # Metrics and reporting utilities
│   ├── feature_extraction/   # Structural, textual, and interaction extractors
│   ├── fusion/               # Multi-modal attention-based fusion
│   └── utils/                # Data loading, helpers, and shared utilities
├── main.py                   # Main entry point
└── README.md
```

In its current form, the repository already reflects the major components of the paper: preprocessing, three-modal feature extraction, fusion, few-shot classification, and evaluation. As the implementation matures, some internals may be refactored into more explicit parsing, graph, and interaction-semantics subpackages to better mirror the full paper architecture.

---

## Core Subsystems

### Data Preparation

The data preparation pipeline is responsible for normalizing Solidity inputs before they are consumed by downstream encoders. This includes:

- contract cleaning and whitespace normalization,
- removal of comments and NatSpec documentation,
- code tokenization for textual models,
- chunking support for long contracts,
- batch preprocessing for dataset-scale experiments.

This stage is intentionally lightweight, but it is important because textual encoders are sensitive to input formatting and contract length. The current implementation already includes working code-cleaning and tokenization utilities. Longer term, this stage can be extended with parser-aware normalization and more explicit metadata capture for multi-contract protocol samples.

### Structural Semantics Module

The structural branch is intended to encode **program semantics beyond surface tokens**. In the paper design, this branch is built around a **Code Property Graph (CPG)** over Solidity contracts, modeling entities such as contracts, functions, variables, calls, assignments, conditions, modifiers, loops, and state writes. The CPG is expected to expose relations such as AST hierarchy, control-flow, data dependencies, call relations, and guard-to-sink paths.

These graph representations are then consumed by a **Gated Graph Neural Network (GGNN)** or equivalent message-passing encoder to obtain a graph-level embedding. This branch is especially important for capturing cases where a proof check, authorization predicate, or modifier should dominate a sensitive state mutation but does not.

**Current implementation status.** The repository documentation already includes a structural extractor and GGNN-style module, but the present implementation still contains **simplified placeholder logic** in parts of graph construction. In particular, the documented version relies on a basic, pattern-driven CPG approximation rather than a fully parser-backed Solidity CPG. As a result, the codebase currently reflects the intended structural design, but not yet the full paper-level semantic fidelity.

### Textual Semantics Module

The textual branch uses **CodeBERT** to encode contract code into a dense semantic representation. This branch is useful for capturing implementation intent, role semantics, naming conventions, and local contextual meaning that may not be easily summarized by structural edges alone.

In practice, the textual module performs:

- Solidity tokenization compatible with transformer input,
- batching and truncation / chunking for long contracts,
- extraction of contextual embeddings,
- pooling and projection into the shared multi-modal feature space.

Among the three branches, the textual encoder is one of the more mature parts of the current implementation. It already benefits from a pretrained representation and provides a stable semantic prior, though it remains insufficient on its own for protocol-grounded cross-chain reasoning.

### Interaction Semantics Module

The interaction branch is the modality that most clearly distinguishes CrossGuard from standard smart contract detectors. Its purpose is to explicitly model **typed cross-chain operations** and the surrounding security logic, rather than treating protocol semantics as incidental tokens.

Representative primitives include:

- message dispatch and message receipt,
- proof and attestation verification,
- validator or quorum checks,
- nonce handling and replay protection,
- chain identifier and domain-separation validation,
- lock–mint and burn–release workflows,
- escrow-related state transitions,
- privileged governance operations such as pause, upgrade, timelock, and multisig controls.

This branch matters because many cross-chain exploits are rooted in broken assumptions about what was verified, when it was verified, and whether sensitive actions were properly gated. A model that sees only syntax may miss these distinctions; an interaction-aware model can represent them as first-class security signals.

**Current implementation status.** The repository currently documents an interaction extractor that detects cross-chain patterns through regex- and heuristic-driven features. This makes the branch useful as an early prototype, but it is still shallower than the paper’s intended design, which emphasizes typed primitives, pre-/post-conditions, and protocol-aware invariant reasoning.

### Multi-Modal Fusion Module

The fusion layer integrates the structural, textual, and interaction representations into a single shared embedding for downstream classification. The design goal is not merely to concatenate features, but to let the model learn **input-conditioned modality importance**. In some contracts, structural dependencies may be most informative; in others, protocol interaction cues or textual intent may carry greater signal.

CrossGuard therefore adopts **attention-based fusion**, where modality embeddings are projected into a shared space and combined through learned weights. This provides two benefits:

1. the resulting representation is more adaptive than a static concatenation pipeline, and
2. the modality weights can support interpretability by exposing which branch contributed most strongly to a prediction.

**Current implementation status.** The codebase already includes a learnable fusion module with modality weighting and interpretable contributions. As the implementation moves closer to the paper formulation, this module is expected to converge toward a lighter-weight normalized weighted-fusion mechanism rather than a generic concat-based attention surrogate.

### Few-Shot Classification Module

CrossGuard uses a **Prototypical Network** as its few-shot classification head. This choice is central to the framework’s data-efficiency claim. Instead of learning a rigid classifier that depends on abundant labeled data, the model learns an embedding space in which examples from the same vulnerability class cluster around a shared prototype.

During episodic training:

- a small **support set** is sampled for each class,
- class prototypes are computed as the mean of support embeddings,
- query examples are classified by distance to these prototypes,
- the entire embedding pipeline is optimized end-to-end through support/query episodes.

This design is especially appropriate for cross-chain vulnerability detection because novel or underrepresented exploit families may appear with only a few labeled examples. Prototype-based inference allows the system to adapt more naturally to such settings than conventional large-data classifiers.

The repository already includes a working prototypical learning implementation with support/query logic and episodic training, making this one of the most paper-aligned components in the current codebase.

---

## Vulnerability Taxonomy and Task Setting

CrossGuard is designed for **cross-chain smart contract vulnerabilities (CCVs)** rather than generic intra-chain bugs alone. The precise taxonomy may evolve with the dataset and experimental protocol, but representative categories include:

- **Message / state verification failure**
- **Bridge contract logic flaw**
- **Validator / oracle trust failure**
- **Centralization or privileged access risk**
- **Protocol invariant violation**
- **Benign (non-vulnerable)** 

These categories reflect the fact that cross-chain exploits often arise from protocol-level mis-specification, weak trust assumptions, or invalid sequencing of verification and state transitions. In practice, the learning task can be framed either as multi-class vulnerability classification or as vulnerability-versus-safe few-shot recognition, depending on dataset design and experiment configuration.

---

## Key Algorithms

### Multi-Modal Fusion

```python
# Input: e_struct, e_text, e_inter (modality embeddings)
# Output: z_fused (unified embedding), α (attention weights)

1. Normalize: z_m = L2Norm(LayerNorm(e_m)) for each modality m
2. Project: z'_m = W_m · z_m  (to shared dimension d)
3. Score: s_m = φ(z'_m)  (lightweight MLP)
4. Attend: α = Softmax([s_struct, s_text, s_inter])
5. Fuse: z_fused = Σ α_m · z'_m
```

### Prototypical Classification

```python
# Input: Support set S={(x_i,y_i)}, Query set Q={x_j}
# Output: Class predictions for Q

1. Encode support: z_i = f_θ(x_i) for all (x_i, y_i) ∈ S
2. Compute prototypes: c_k = (1/K) Σ z_i where y_i = k
3. Encode queries: z_j = f_θ(x_j) for all x_j ∈ Q
4. Classify: p(y=k|x_j) ∝ exp(-||z_j - c_k||²)
```

### Episodic Training

```python
# Meta-learning loop for N-way K-shot learning

For each episode:
    1. Sample N classes, K support + Q query per class
    2. Extract multi-modal features for all samples
    3. Fuse modalities: z = Fuse(z_struct, z_text, z_inter)
    4. Compute class prototypes from support set
    5. Compute loss: L = -Σ log p(y|x, support_set)
    6. Update θ ← θ - η∇_θ L
```

### Mathematical Formulation

**Feature Extraction:**
- Structural: z_s = GGNN(CPG(x)) ∈ ℝ^256
- Textual: z_t = CodeBERT(x) ∈ ℝ^768
- Interaction: z_i = ExtractPrimitives(x) ∈ ℝ^256

**Fusion:**
- α = Softmax([φ(W_s·z_s), φ(W_t·z_t), φ(W_i·z_i)])
- z = α_s·W_s·z_s + α_t·W_t·z_t + α_i·W_i·z_i ∈ ℝ^256

**Classification:**
- Prototype: c_k = (1/|S_k|) Σ_{x∈S_k} f(x)
- Distance: d_k(x) = ||f(x) - c_k||²
- Prediction: p(y=k|x) = exp(-d_k(x)) / Σ_j exp(-d_j(x))

---

## Training and Inference

CrossGuard is trained in an **episodic few-shot** setting.

For each training episode:

1. a subset of vulnerability classes is selected,
2. a small number of support samples is drawn per class,
3. query samples are drawn from the same episode classes,
4. each contract is encoded by the structural, textual, and interaction branches,
5. the modality embeddings are fused into a shared representation,
6. class prototypes are computed from the support set,
7. query predictions are produced from distances to prototypes.

This corresponds to the standard **support/query** paradigm of **Prototypical Networks**. Inference follows the same logic: given a small set of exemplars for each target class, the model computes prototypes in the fused embedding space and assigns new contracts to their nearest class prototypes.

This workflow is attractive for scarce-label cross-chain security because it supports:

- adaptation to rare classes,
- one-shot and few-shot settings,
- extension to new exploit families with minimal new supervision,
- more stable behavior than training a full conventional classifier on extremely small data.

---

## Evaluation

The framework is designed to support evaluation under both standard classification and few-shot protocol-aware settings. Representative metrics include:

- **precision**,
- **recall**,
- **macro-F1**,
- **micro-F1**,
- **PR-AUC**,
- per-class reporting and confusion analysis where appropriate.

A core part of the evaluation philosophy is to measure performance under **low-shot regimes** such as 1-shot, 5-shot, or 10-shot episodes, and to assess the contribution of each modality through ablation. In a full paper-aligned setup, this should be complemented by **leakage-conscious splits** such as project-wise, protocol-aware, or time-aware partitioning, since naive random splits can overstate generalization in smart contract corpora.

The current repository already provides a metrics module for common classification measures. As the research artifact matures, evaluation is expected to expand toward more rigorous split strategies, ablations, and robustness studies consistent with the accompanying paper.

---

## Experiments

CrossGuard is organized to support experiments along several axes relevant to cross-chain vulnerability detection:

- **full multi-modal evaluation** using structural, textual, and interaction branches together,
- **single-modality and leave-one-modality-out ablations**,
- comparison of **few-shot regimes** such as 1-shot / 5-shot / 10-shot,
- analysis of the impact of the interaction branch on protocol-aware exploit detection,
- analysis of structural semantics through the CPG/GGNN path,
- comparison between prototype-based learning and more conventional supervised baselines,
- cross-protocol or cross-project generalization studies when dataset metadata permit.

Representative execution entry points are already exposed through the training and testing scripts in `scripts/`. As the implementation evolves, these scripts can be extended into a richer experiment runner supporting repeatable seeds, ablation flags, and more explicit dataset-split policies.

---
## Quick Start

### Installation

```bash
# 1. Clone repository
git clone <repository-url>
cd crossguard

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
pip install slither-analyzer
```

### Basic Usage

```bash
# Check installation
python run.py check

# Run smoke tests
python run.py test-smoke

# Train model (quick test)
python run.py train --data-dir data/train --n-episodes 1000

# Test model
python run.py test --model-dir output/models/best_model --data-dir data/test
```

### Dataset Structure

Organize your contracts as:
```
data/
├── train/
│   ├── vulnerability_class_1/
│   │   ├── contract1.sol
│   │   └── contract2.sol
│   └── vulnerability_class_2/
│       └── ...
├── val/
└── test/
```

### Python API

```python
from src.pipeline.integrated_pipeline import CrossGuardPipeline

# Initialize pipeline
pipeline = CrossGuardPipeline(config_path='configs/default.yaml')

# Extract features from a contract
code = open('contract.sol').read()
features = pipeline.extract_features(code)

# Fuse multi-modal features
result = pipeline.fuse_features(features)
print(result['modality_contributions'])
# Output: {'structural': 0.35, 'textual': 0.40, 'interaction': 0.25}
```

---

## Citation

If you use this codebase in your research, please cite the accompanying CrossGuard paper.

```bibtex
@article{crossguard2026,
  title   = {CrossGuard: A Multi-Modal Few-Shot Learning Framework for Detecting Cross-Chain Smart Contract Vulnerabilities},
  author  = {Tran, Tuan-Dung and Le Quoc, Khoi and Pham, Van-Hau},
  year    = {2026}
}
```
