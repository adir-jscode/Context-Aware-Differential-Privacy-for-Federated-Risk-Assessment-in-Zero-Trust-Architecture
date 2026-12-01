# UNSW-NB15 Data Understanding Report

- Combined shape: 257,673 rows x 46 columns
- Missing values: 0
- Exact duplicate rows: 0
- Duplicate IDs: 82,332
- Rows in repeated feature vectors: 119,701
- Mixed-label repeated-vector groups: 414
- Infinite values: 0
- Numeric features: 39
- Categorical features: proto, service, state

## Target distribution

- Binary label: {0: 93000, 1: 164673}
- Attack categories: {'Normal': 93000, 'Generic': 58871, 'Exploits': 44525, 'Fuzzers': 24246, 'DoS': 16353, 'Reconnaissance': 13987, 'Analysis': 2677, 'Backdoor': 2329, 'Shellcode': 1511, 'Worms': 174}

## Model decisions

- Predict `label` only.
- Exclude `id` and `attack_cat` from binary inputs.
- Exclude 1,758 rows in 414 mixed-label repeated-vector groups.
- Retain consistent repeated vectors, but prevent them crossing train/validation/test partitions.
- Fit all preprocessing on training data only.