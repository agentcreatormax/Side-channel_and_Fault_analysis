# Hardware Security Submissions: Fault Analysis & Side-Channel Attacks

This repository contains full source code, scripts, verification modules, and documentation for the three hardware security assignments completed under Prof. Chester Rebeiro (Jan–April 2026).

---

## Directory Structure & Path Map

```text
.
├── README.md
├── combined_problem_statement.tex
├── docs/
│   ├── Assignment_Report.pdf
│   └── plots/
│       ├── present_correlation_vs_traces.png
│       ├── present_metrics_guessing_entropy.png
│       ├── aes_delta_c_pattern.png
│       ├── kyber_correlation_vs_traces.png
│       └── kyber_montgomery_intermediates.png
├── part1_present/
│   ├── CS23B025_PRESENT.py
│   └── metrics.py
├── part2_aes_dfa/
│   ├── dfa_8.py
│   ├── aes.cpp
│   ├── correct_ct.txt
│   ├── faulty_ct_1.txt ... faulty_ct_N.txt
│   └── roundkeys.txt
└── part3_kyber_sca/
    ├── CS23B025.py
    ├── correlation_scores.npy
    └── CS23B025_key.txt
```

---

## Detailed File & Image Path Explanations

### Part 1: PRESENT Side-Channel Attack (`part1_present/`)
* **`CS23B025_PRESENT.py`**: Reads `plaintexts.npy` and `traces.npy`, computes 16-nibble vectorized Pearson correlation using the Hamming Weight model, executes a Breadth-First Search (BFS) in subkey rank space, brute-forces the 16-bit key tail, and outputs `<RoundKeyHex> <MasterKeyHex>`.
* **`metrics.py`**: Auxiliary library providing implementations for Hamming Distance (HD), Mutual Information (MI), Kullback-Leibler (KL) Divergence, and Kolmogorov-Smirnov (KS) test metrics.

#### Figures & Visualizations (`docs/plots/`)
* **`present_correlation_vs_traces.png`**:
  * **Path**: `docs/plots/present_correlation_vs_traces.png`
  * **Explanation**: Plots Pearson correlation coefficient ($y$-axis) against trace volume ($x$-axis, $0$ to $15,000$ traces). Demonstrates key convergence where the correct subkey hypothesis emerges distinctly above the noise floor at $\sim 2,500$ traces.
* **`present_metrics_guessing_entropy.png`**:
  * **Path**: `docs/plots/present_metrics_guessing_entropy.png`
  * **Explanation**: Evaluates key recovery efficiency across statistical metrics (Pearson HW vs. HD, MI, KL, KS) measured by Guessing Entropy as a function of trace count.

---

### Part 2: AES-128 Differential Fault Analysis (`part2_aes_dfa/`)
* **`dfa_8.py`**: Main DFA script. Reads `correct_ct.txt` and `faulty_ct_*.txt` files, calculates XOR difference vectors ($\Delta C$), identifies fault injection at Round 8 (16 non-zero bytes), solves state quadruplets for $K_{10}$, inverts the AES key schedule to derive $K_0$, updates `aes.cpp`, and compiles/executes verification.
* **`aes.cpp`**: C++ implementation of AES-128 encryption used for end-to-end verification that $	ext{AES}(P, K_0) == C_{	ext{correct}}$.
* **`roundkeys.txt`**: Generated text output recording recovered round key byte arrays.

#### Figures & Visualizations (`docs/plots/`)
* **`aes_delta_c_pattern.png`**:
  * **Path**: `docs/plots/aes_delta_c_pattern.png`
  * **Explanation**: Heatmap displaying non-zero byte positions of ciphertext XOR differences ($\Delta C = C \oplus C^*$). Illustrates full state corruption (16 affected bytes) confirming a single-byte fault injected prior to the Round 8 MixColumns operation.

---

### Part 3: Kyber (ML-KEM) Post-Quantum SCA (`part3_kyber_sca/`)
* **`CS23B025.py`**: Automated CPA script. Loads `polynomials.csv` ($r$) and `power traces.csv`, standardizes trace matrices, models 12-bit HW hypotheses for all $N=256$ polynomial coefficients across $Q=3329$ candidates, converts Montgomery representations via scaling factor $767$, and exports coefficients.
* **`CS23B025_key.txt`**: Formatted list containing all 256 recovered coefficients of secret polynomial $S_1$.
* **`correlation_scores.npy`**: Saved $256 	imes 3329$ correlation matrix used for metric analysis.

#### Figures & Visualizations (`docs/plots/`)
* **`kyber_correlation_vs_traces.png`**:
  * **Path**: `docs/plots/kyber_correlation_vs_traces.png`
  * **Explanation**: Plot of peak correlation score vs. trace count for correct vs. candidate coefficients of $S_1$, showing distinct separation for the true hypothesis.
* **`kyber_montgomery_intermediates.png`**:
  * **Path**: `docs/plots/kyber_montgomery_intermediates.png`
  * **Explanation**: Comparative CPA performance evaluation across Montgomery multiplication intermediates ($m_0, m_1, m_2, m_3$) under Hamming Weight and Hamming Distance leakage models.

---

## Execution Instructions

### 1. PRESENT Side-Channel Attack
```bash
cd part1_present/
python3 CS23B025_PRESENT.py present_plaintext_group1.npy present_traces_group1.npy
```

### 2. AES-128 Fault Attack (DFA)
```bash
cd part2_aes_dfa/
python3 dfa_8.py
```

### 3. Kyber Pointwise Multiplication SCA
```bash
cd part3_kyber_sca/
python3 CS23B025.py polynomials.csv power_traces.csv
```
