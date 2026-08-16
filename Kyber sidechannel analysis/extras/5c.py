import sys, ast, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

Q         = 3329
KEY_SCALE = 767

hw_lut = np.zeros(65536, dtype=np.uint8)
for i in range(65536):
    hw_lut[i] = bin(i).count('1')


# ══════════════════════════════════════════════════════════════════════════════
# ADD THIS FUNCTION TO CS23B025.py  (HD leakage model)
# ══════════════════════════════════════════════════════════════════════════════

def fast_hw_matrix_hd(r_col: np.ndarray) -> np.ndarray:
    r      = r_col.astype(np.int64)
    s      = np.arange(Q, dtype=np.int64)
    prod   = (r[:, None] * s[None, :]) % Q        # (N, Q)
    nibble = ((prod >> 8) & 0x0F).astype(np.uint16)  # (N, Q) current

    prev           = np.zeros_like(nibble)         # previous nibble
    prev[1:]       = nibble[:-1]                   # shift down by 1 row

    xor_val        = nibble ^ prev                 # (N, Q)
    return hw_lut[xor_val].astype(np.float32)      # HW of XOR

# ══════════════════════════════════════════════════════════════════════════════


# ── HW model (same as CS23B025.py) ───────────────────────────────────────────

def fast_hw_matrix_hw(r_col: np.ndarray) -> np.ndarray:
    """HW of high nibble — same as CS23B025.py fast_hw_matrix()."""
    r      = r_col.astype(np.int64)
    s      = np.arange(Q, dtype=np.int64)
    prod   = (r[:, None] * s[None, :]) % Q
    nibble = (prod >> 8) & 0x0F
    return hw_lut[nibble].astype(np.float32)


# ── Pearson peak ──────────────────────────────────────────────────────────────

def pearson_peak(hw_mat, traces_c, traces_std):
    """Returns (Q,) peak |Pearson r| per hypothesis."""
    hw_c   = hw_mat - hw_mat.mean(axis=0, keepdims=True)
    hw_std = np.sqrt((hw_c**2).sum(axis=0))
    hw_std = np.where(hw_std < 1e-10, 1e-10, hw_std)
    corr   = (hw_c.T @ traces_c) / (hw_std[:, None] * traces_std[None, :])
    return np.max(np.abs(corr), axis=1)


# ── Key rank ──────────────────────────────────────────────────────────────────

def key_rank(peak, correct_hyp):
    """Rank of correct_hyp in descending peak list. 1 = best."""
    return int((peak > peak[correct_hyp]).sum()) + 1


# ── Guessing Entropy ──────────────────────────────────────────────────────────

def compute_ge(r_col, traces, traces_std_full, correct_hyp,
               model_fn, n_traces, n_experiments=30):
    N_full = r_col.shape[0]
    ranks  = []

    for _ in range(n_experiments):
        idx   = np.random.choice(N_full, n_traces, replace=False)
        r_sub = r_col[idx]
        t_sub = traces[idx]

        tc  = t_sub - t_sub.mean(axis=0)
        ts  = traces_std_full

        hw   = model_fn(r_sub)
        peak = pearson_peak(hw, tc, ts)
        ranks.append(key_rank(peak, correct_hyp))

    ranks  = np.array(ranks)
    return float(ranks.mean()), float((ranks == 1).mean())


# ── Load partial key ──────────────────────────────────────────────────────────

def load_hints(path):
    text = open(path).read().strip()
    if text.startswith('['):
        vals = ast.literal_eval(text)
        return {i: int(v) for i, v in enumerate(vals)}
    hints = {}
    for line in text.splitlines():
        parts = line.strip().split(',')
        if len(parts) == 2:
            hints[int(parts[0])] = int(parts[1])
    return hints


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 4:
        print("Usage: python3 q5c_hd_vs_hw.py polynomials.csv power_traces.csv "
              "partial_secret_key.txt")
        sys.exit(1)

    polys  = pd.read_csv(sys.argv[1], header=None).values.astype(np.int64)
    traces = pd.read_csv(sys.argv[2], header=None).values.astype(np.float32)
    hints  = load_hints(sys.argv[3])
    N_max  = polys.shape[0]

    # Use first known non-zero coefficient
    coeff_idx   = next((i for i, v in sorted(hints.items()) if v != 0), 0)
    true_key    = hints[coeff_idx]
    correct_hyp = (true_key * pow(KEY_SCALE, -1, Q)) % Q

    print(f"[Q5c] coeff={coeff_idx}  true_key={true_key}  hyp={correct_hyp}")

    r_col      = polys[:, coeff_idx].astype(np.int64)
    traces_std = np.sqrt(((traces - traces.mean(axis=0))**2).sum(axis=0))
    traces_std = np.where(traces_std < 1e-10, 1e-10, traces_std)

    # Trace counts — not too many since each needs n_experiments runs
    counts  = np.unique(np.geomspace(20, min(N_max, 2000), 18).astype(int))
    n_exp   = 25   # experiments per point (increase for smoother curves)

    print(f"[Q5c] {len(counts)} trace counts, {n_exp} experiments each")
    print(f"      Models: HW (high nibble) | HD (consecutive XOR)\n")

    ge_hw, sr_hw = [], []
    ge_hd, sr_hd = [], []
    t0 = time.time()

    for n in counts:
        gew, srw = compute_ge(r_col, traces, traces_std, correct_hyp,
                              fast_hw_matrix_hw, n, n_exp)
        ged, srd = compute_ge(r_col, traces, traces_std, correct_hyp,
                              fast_hw_matrix_hd, n, n_exp)
        ge_hw.append(gew); sr_hw.append(srw)
        ge_hd.append(ged); sr_hd.append(srd)

        elapsed = time.time() - t0
        print(f"  N={n:5d}  GE_HW={gew:7.2f} ({srw*100:5.1f}%)  "
              f"GE_HD={ged:7.2f} ({srd*100:5.1f}%)  [{elapsed:.0f}s]")

    # ── Plot 1: Guessing Entropy ───────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(counts, ge_hw, 'b-o', lw=2.0, ms=4, label='Hamming Weight (HW)')
    ax.plot(counts, ge_hd, 'r-s', lw=2.0, ms=4, label='Hamming Distance (HD)')
    ax.axhline(y=1, color='gray', ls='--', lw=0.9, label='GE = 1 (perfect)')
    ax.set_xlabel('Number of traces', fontsize=12)
    ax.set_ylabel('Guessing Entropy (mean rank)', fontsize=12)
    ax.set_title(f'Guessing Entropy: HW vs HD\n'
                 f'Coeff [{coeff_idx}], {n_exp} experiments/point', fontsize=12)
    ax.legend(fontsize=10)
    ax.set_yscale('log')
    ax.set_ylim(bottom=0.8)
    ax.grid(True, alpha=0.3)

    # ── Plot 2: Success Rate ───────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.plot(counts, [x * 100 for x in sr_hw], 'b-o', lw=2.0, ms=4,
             label='HW')
    ax2.plot(counts, [x * 100 for x in sr_hd], 'r-s', lw=2.0, ms=4,
             label='HD')
    ax2.axhline(y=100, color='gray', ls='--', lw=0.9)
    ax2.set_xlabel('Number of traces', fontsize=12)
    ax2.set_ylabel('Key Recovery Success Rate (%)', fontsize=12)
    ax2.set_title(f'Success Rate: HW vs HD\n'
                  f'Coeff [{coeff_idx}], {n_exp} experiments/point', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.set_ylim(-5, 105)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('q5c_guessing_entropy.png', dpi=150)
    print("\n[Q5c] Saved → q5c_guessing_entropy.png")


if __name__ == '__main__':
    main()