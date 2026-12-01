# Context-Aware Differential Privacy for Federated Risk Assessment in Zero Trust Architecture
## Complete Research Implementation Plan

## 1. Research objective and system overview

Build and evaluate a context-aware differential privacy (DP) federated learning (FL) prototype for network threat detection in a simulated Zero Trust Architecture (ZTA) environment.

Keep two analytical outputs separate:

1. **Network threat detection:** predict whether a network-flow record is normal or malicious using UNSW-NB15.
2. **Context-risk assessment:** evaluate network-session and supplementary Zero Trust context and assign LOW, MEDIUM, or HIGH context risk.

The context tier is a policy input for the proposed privacy-allocation strategy. It is not the attack label and must not be confused with the model's attack probability.

### High-level pipeline

1. Dataset understanding and exploratory data analysis.
2. Leakage-aware preprocessing and feature engineering.
3. Context extraction and enrichment.
4. Context-risk scoring and classification.
5. Centralized machine-learning baseline.
6. Federated learning with FedAvg across three simulated organizations.
7. Differential privacy with DP-SGD and privacy accounting.
8. Context-aware privacy allocation.
9. Zero Trust policy decision and enforcement simulation.
10. Experimental evaluation, ablation studies, and reporting.

## 2. Recommended technology stack

| Area | Technology | Role |
|---|---|---|
| Notebook environment | Jupyter / Google Colab | Iterative research |
| Data processing | Pandas, NumPy | Loading and transforming data |
| Visualization | Matplotlib, Seaborn | EDA and result plots |
| Classical ML | Scikit-learn | Preprocessing and baselines |
| Deep learning | PyTorch | MLP implementation |
| Federated learning | Flower | FL clients, server, FedAvg |
| Differential privacy | Opacus | Record-level DP-SGD |
| Evaluation | Scikit-learn | Metrics and reports |
| Explainability | SHAP (optional) | Feature interpretation |
| Experiment tracking | CSV / JSON initially | Reproducibility |

Develop with Pandas, Scikit-learn, and PyTorch first. Add Flower and Opacus only after the centralized baseline works.

## 3. Suggested project structure

```text
context-aware-dp-fl/
├── data/
│   ├── raw/unsw_train.csv
│   ├── processed/
│   └── enriched/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_preprocessing_feature_engineering.ipynb
│   ├── 03_context_enrichment.ipynb
│   ├── 04_context_risk_classification.ipynb
│   ├── 05_centralized_baseline.ipynb
│   ├── 06_federated_learning.ipynb
│   ├── 07_differential_privacy.ipynb
│   ├── 08_adaptive_dp_federated_learning.ipynb
│   ├── 09_zero_trust_integration.ipynb
│   └── 10_final_evaluation.ipynb
├── src/
│   ├── data/{preprocessing.py, context_generator.py}
│   ├── models/mlp.py
│   ├── context/risk_scoring.py
│   ├── federated/{client.py, server.py}
│   ├── privacy/{dp_training.py, privacy_accounting.py}
│   └── zta/policy_engine.py
├── experiments/
│   ├── configs/
│   ├── results/
│   └── plots/
├── requirements.txt
└── README.md
```

Start in notebooks. Move stable, reusable functions into `src/` after validating them.

## 4. Stage-by-stage implementation

### Stage 0 — Environment and reproducibility

Install the initial packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy torch jupyter ipykernel
```

Install later, when needed:

```bash
pip install flwr opacus
```

Set and record random seeds. Record Python and library versions. Save experiment configurations, metrics, model checkpoints, and privacy-accountant outputs.

**Deliverables:** working environment, project structure, reproducible seed, and successful dataset loading.

### Stage 1 — Dataset understanding and EDA

**Notebook:** `01_data_understanding.ipynb`

Tasks:

1. Load UNSW-NB15 and inspect dimensions, columns, data types, and sample rows.
2. Build a data dictionary for all fields used in the research.
3. Check missing values, exact duplicates, duplicate IDs, duplicate feature vectors excluding `id`, constant columns, and infinite values.
4. Inspect the `label` distribution and `attack_cat` distribution.
5. Analyze numeric and categorical feature distributions.
6. Inspect correlations and relationships with the target.
7. Investigate heavy-tailed features, outliers, and suspicious values.
8. Investigate potential leakage, especially `id` and `attack_cat`.
9. Record findings and decisions in the notebook.

For the initial binary task, predict `label`. Exclude `id` and `attack_cat` from model inputs. `attack_cat` is the attack-category target for a separate multiclass task, not a valid input to the binary model. Do not blindly remove repeated feature vectors: investigate them and document the choice.

**Deliverables:** EDA notebook, data-quality report, plots, data dictionary, leakage decisions.

### Stage 2 — Preprocessing and feature engineering

**Notebook:** `02_preprocessing_feature_engineering.ipynb`

1. Define `y = label` and remove `id`, `label`, and `attack_cat` from binary input features.
2. Create train, validation, and test partitions. A possible starting split is 70/15/15 with stratification.
3. Consider a time-aware or group-aware split if the available data supports it. A random stratified split can be optimistic when related network records occur across partitions.
4. Identify numerical and categorical features.
5. Fit preprocessing on training data only:
   - numeric: median imputation and RobustScaler;
   - categorical: most-frequent imputation and OneHotEncoder with unknown-category handling.
6. Apply the fitted transformer to validation and test partitions.
7. Engineer network features, for example:
   - total packets = `spkts + dpkts`;
   - total bytes = `sbytes + dbytes`;
   - packet ratio = `spkts / (dpkts + 1)`;
   - byte ratio = `sbytes / (dbytes + 1)`;
   - directional bytes per packet.
8. Compare baseline features with engineered features. Apply log transforms only as a measured experiment.
9. Save the fitted preprocessing pipeline and feature names.

**Deliverables:** split datasets, fitted transformer, feature-engineering function, final feature dimensions.

### Stage 3 — Context extraction and enrichment

**Notebook:** `03_context_enrichment.ipynb`

Separate context into two sources.

**A. Network context derived from UNSW-NB15**

Possible fields include `proto`, `service`, `state`, `dur`, `spkts`, `dpkts`, `sbytes`, `dbytes`, `ct_src_ltm`, `ct_dst_ltm`, `ct_srv_src`, `ct_srv_dst`, `sinpkt`, `dinpkt`, `sttl`, `dttl`, `sloss`, `dloss`, and `tcprtt`.

These are network-flow/session indicators. They are not direct observations of a person's identity, device health, or geographic location.

**B. Supplementary Zero Trust context**

UNSW-NB15 does not directly supply all proposed ZTA context. Create a clearly labelled simulation or use a documented external source for attributes such as:

- organization (hospital, enterprise, bank);
- user role (employee, manager, admin);
- device managed/compliant status;
- internal/external network context;
- business-hours/out-of-hours access;
- IP reputation (trusted, unknown, suspicious);
- requested resource or access scope.

Generate supplementary data using documented, organization-specific scenario distributions. Do not derive these fields from `label` or `attack_cat`; doing so creates artificial target leakage. Preserve a stable event identifier and row mapping.

**Deliverables:** network-context extraction function, synthetic context generator or external context source, organization profiles, enriched event dataset, generation documentation.

### Stage 4 — Context-risk scoring and classification

**Notebook:** `04_context_risk_classification.ipynb`

Begin with a transparent, rule-based scoring system. One initial experimental weighting is:

| Component | Example weight |
|---|---:|
| Network-behaviour risk | 0.30 |
| Identity/access risk | 0.20 |
| Device risk | 0.20 |
| Location/time risk | 0.15 |
| IP-reputation risk | 0.15 |

Map each component to a score from 0 to 100. Learn numeric thresholds (for example, unusual connection frequency) from the training partition only.

Calculate:

\[
R = 0.30N + 0.20I + 0.20D + 0.15L + 0.15P
\]

A first policy can map scores 0–29 to LOW, 30–59 to MEDIUM, and 60–100 to HIGH. These are initial policy parameters, not universal security standards. Test sensitivity to weights and thresholds.

Create 10–20 manually specified scenarios and verify that the outputs match the documented policy rationale. Do not use UNSW `label` or `attack_cat` as context-risk ground truth. If a classifier is trained on rule-generated labels, describe it as a surrogate of the rules, not independent validation of real-world risk.

**Deliverables:** risk-scoring function, tiers, scenario tests, score distribution, sensitivity analysis.

### Stage 5 — Centralized baseline

**Notebook:** `05_centralized_baseline.ipynb`

Use binary `label` prediction as the first task. Train Logistic Regression, Random Forest, and MLP.

A starting MLP is input → 128 → 64 → 32 → 1 output logit, with ReLU hidden activations. Use `BCEWithLogitsLoss` for binary training. Apply sigmoid only when probabilities are needed.

Possible starting settings: Adam, learning rate 0.001, batch size 64, up to 30 epochs. Tune on validation data. Compare performance using accuracy, precision, recall, F1, ROC-AUC, PR-AUC, false-negative rate, and confusion matrix. Emphasize false negatives in the security analysis.

**Deliverables:** trained models, learning curves, validation/test metrics, saved model and preprocessing pipeline.

### Stage 6 — Federated learning with FedAvg

**Notebook:** `06_federated_learning.ipynb`

1. Divide only the training partition among three simulated clients: hospital, enterprise, and bank.
2. Keep validation and test sets separate for global evaluation.
3. Simulate non-IID data using a Dirichlet label partition, testing α values such as 0.1, 0.5, and 1.0.
4. Report each client's class and context distribution.
5. Implement local training and FedAvg aggregation:

\[
w_{global} = \sum_{k=1}^{K}\frac{n_k}{\sum_j n_j}w_k
\]

6. Track global validation performance after every communication round.
7. Compare centralized MLP with non-private FedAvg.

These clients are simulated partitions, not real hospital, enterprise, or bank datasets. State this limitation.

**Deliverables:** three clients, FedAvg implementation, global checkpoints, per-round metrics, client-distribution plots.

### Stage 7 — Differential privacy

**Notebook:** `07_differential_privacy.ipynb`

First define the privacy unit:

- **Record-level DP:** protects an individual training record.
- **Client-level DP:** protects an organization's contribution.

These are different guarantees. Start with record-level DP-SGD using Opacus as a baseline. DP-SGD clips per-example gradients and adds calibrated Gaussian noise. Record the clipping norm, noise multiplier, sampling rate, batch size, number of steps, δ, and accountant configuration.

Do not assume an arbitrary ε target is achieved by choosing a noise multiplier by guesswork. Calibrate the mechanism and report the accountant's actual result. Privacy losses compose across training steps and federated rounds; do not reset the accountant each round.

Then compare non-private FL with fixed-DP FL at multiple privacy levels. For client-level privacy, investigate clipping and noise on client updates and a compatible client-level accountant; ordinary record-level Opacus training does not establish client-level DP.

**Deliverables:** DP-SGD implementation, accountant logs, fixed-DP FL baseline, formal privacy-unit and composition description.

### Stage 8 — Context-aware privacy allocation

**Notebook:** `08_adaptive_dp_federated_learning.ipynb`

A practical first implementation is **client/round-level adaptation**:

1. Aggregate each simulated organization's context profile for a round using a documented rule.
2. Map the profile to a context tier.
3. Select a privacy mechanism/noise configuration for that client/round.
4. Maintain cumulative accounting across all rounds.
5. Enforce a total privacy budget and stop or change training when the budget is exhausted.
6. Compare with a fixed-DP baseline under comparable privacy accounting.

The proposal's illustrative mapping is LOW ε=5.0, MEDIUM ε=2.0, HIGH ε=0.5. These values are not a complete DP guarantee. A different ε per event cannot simply be passed to an ordinary Opacus loop and assumed valid. Per-event heterogeneous privacy requires a mechanism and accountant designed for that setting.

Also analyze whether the context used to select ε is itself sensitive. The selection of a privacy budget based on private context can leak information unless handled by the formal mechanism.

**Deliverables:** context-to-policy mapping, adaptive training policy, cumulative accountant, fixed-vs-adaptive comparison, limitations.

### Stage 9 — Zero Trust integration

**Notebook:** `09_zero_trust_integration.ipynb`

Use two independent signals:

- network threat probability from the MLP;
- context-risk tier from Stage 4.

Implement a simulated Policy Decision Point (PDP) that returns GRANT, MFA, or DENY. Implement a Policy Enforcement Point (PEP) that simulates the action. Test cases must include malicious traffic from an otherwise trusted context and normal traffic from an unmanaged device. Trusted context must not override a strong attack signal.

**Deliverables:** PDP/PEP functions, scenario tests, decision distributions.

### Stage 10 — Final evaluation

**Notebook:** `10_final_evaluation.ipynb`

| Experiment | FL | DP | Context-aware |
|---|---|---|---|
| E1 centralized baseline | No | No | No |
| E2 FedAvg baseline | Yes | No | No |
| E3 fixed-DP FedAvg | Yes | Yes | No |
| E4 context-aware DP-FL | Yes | Yes | Yes |
| E5 context ablation | Yes | Yes | Removed |
| E6 privacy sensitivity | Yes | Yes | Different policies |

Report:

- **Security:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC, false-negative rate.
- **Privacy:** actual ε, δ, noise multiplier, clipping norm, cumulative expenditure.
- **Federated learning:** communication rounds, bytes transmitted, training time, per-client and global performance.
- **Context policy:** tier distribution, scenario consistency, MFA/deny rates, sensitivity to weights and thresholds.

Visualize performance over communication rounds, utility versus privacy expenditure, client performance, context-tier distributions, and ablation results.

## 5. Research questions and hypotheses

Possible research questions:

- RQ1: Can FL detect network attacks without centralizing participating clients' training records?
- RQ2: What is the impact of DP on federated attack-detection performance?
- RQ3: Can context-aware privacy allocation improve privacy-budget utilization compared with fixed allocation under a defined threat model?
- RQ4: How do non-IID client distributions affect convergence and per-client performance?
- RQ5: How can network threat predictions and contextual risk support ZTA decisions?

Possible hypotheses to test:

- H1: FedAvg can achieve useful attack-detection performance without pooling local training records.
- H2: Stronger DP protection introduces a measurable utility trade-off.
- H3: Context-aware allocation can improve privacy-budget utilization under the chosen formal mechanism and assumptions.
- H4: Non-IID client distributions affect convergence and per-client performance.

These are hypotheses, not assumed results.

## 6. Important methodological cautions

1. **Separate the two risk concepts.** Network attack probability and context-risk tier are different outputs.
2. **Avoid leakage.** Exclude `id` and `attack_cat` from binary model inputs. Do not use attack labels to generate synthetic context or context-risk labels.
3. **Do not blindly drop duplicates.** Repeated feature vectors may be legitimate. Investigate and report them.
4. **Fit preprocessing only on training data.** Reuse fitted transformations for validation, test, and clients.
5. **Be precise about simulated data.** Synthetic context and simulated organizations are experimental constructs, not observed ZTA telemetry.
6. **Be precise about DP.** State the privacy unit, adjacency definition, δ, sampling scheme, clipping, noise, accountant, and composition.
7. **Do not equate FL with DP.** FL keeps raw records local in the intended protocol; it does not by itself guarantee privacy of model updates.
8. **Do not equate context risk with privacy sensitivity.** Justify the relationship between the context tier and privacy allocation.
9. **Use validation for model/policy tuning.** Do not tune on the final test set.
10. **Report limitations.** A single UNSW-NB15 dataset partitioned into three clients is a simulation of organizations, not a multi-institution deployment.

## 7. Development order

1. Dataset understanding and EDA.
2. Preprocessing and feature engineering.
3. Context extraction and enrichment.
4. Context-risk scoring.
5. Centralized baselines.
6. Non-private federated learning.
7. Fixed-DP federated learning.
8. Context-aware privacy allocation.
9. ZTA policy simulation.
10. Final experiments and reporting.

Do not start Flower or Opacus before the data pipeline and centralized baseline are stable.

## 8. First notebook completion criteria

Start with `01_data_understanding_EDA.ipynb` and complete:

1. Research objective and dataset description.
2. Imports and reproducibility.
3. Dataset loading.
4. Shape, columns, and data types.
5. Data dictionary.
6. Missing-value analysis.
7. Duplicate analysis.
8. Target and attack-category distributions.
9. Numerical and categorical feature analysis.
10. Correlation analysis.
11. Outlier and heavy-tail analysis.
12. Leakage investigation.
13. Findings and decisions.

The notebook should end with explicit decisions about target columns, excluded features, data-quality issues, and the next preprocessing steps.
