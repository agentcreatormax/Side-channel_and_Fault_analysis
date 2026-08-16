"""
Q5(a) — Correlation Score vs Number of Traces

Usage:
    python3 q5a_plot.py polynomials.csv power_traces.csv CS23B025_key.txt
"""

import sys, ast
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import CS23B025 as attack


def load_key(path):
    return [int(v) for v in ast.literal_eval(open(path).read().strip())]


def plot_traces_corl(poly_coeffs, traces, recovered_key, key_ind=0):
    correct_key = int(recovered_key[key_ind])
    inv_x       = pow(attack.X, -1, attack.Q)          # 2704
    correct_hyp = int((correct_key * inv_x) % attack.Q)

    print(f"\n[Q5a] coeff={key_ind}  true_key={correct_key}  hyp={correct_hyp}")

    N_max       = traces.shape[0]
    trace_sizes = list(range(5, N_max + 1, 50))
    if trace_sizes[-1] != N_max:
        trace_sizes.append(N_max)

    correct_corrs   = []
    all_wrong_corrs = []

    traces_c_full, traces_std_full = attack.preprocess_traces(traces)

    for i, size in enumerate(trace_sizes):
        r     = poly_coeffs[:size, key_ind].astype(np.uint32)
        all_s = np.arange(attack.Q, dtype=np.uint32)

        products = (all_s[:, None] * r[None, :]) % attack.Q
        models   = attack.HW12[products.astype(np.uint16) & attack.REF_MASK]

        # reuse preprocess on the subset
        tc, ts = attack.preprocess_traces(traces[:size])
        scores = attack.compute_scores(models, tc, ts)          # (Q,)

        correct_corrs.append(float(scores[correct_hyp]))
        wrong = np.delete(scores, correct_hyp)
        all_wrong_corrs.append(wrong)

        if (i + 1) % 10 == 0 or i == len(trace_sizes) - 1:
            print(f"  [{i+1}/{len(trace_sizes)}] N={size}  "
                  f"correct={scores[correct_hyp]:.4f}")

    wrong_matrix = np.array(all_wrong_corrs, dtype=np.float32)

    fig, ax = plt.subplots(figsize=(12, 6))

    step = max(1, (attack.Q - 1) // 500)
    ax.plot(trace_sizes, wrong_matrix[:, ::step],
            color='black', linewidth=0.5, alpha=0.15)
    ax.plot([], [], color='gray', linewidth=1.5, label='All wrong keys')

    ax.plot(trace_sizes, correct_corrs,
            color='tab:red', linewidth=1.5,
            label=f'Correct key ({correct_key})', zorder=10)
    ax.scatter(trace_sizes[-1], correct_corrs[-1],
               color='tab:red', zorder=11, s=30)

    ax.set_xlabel('Number of traces', fontsize=12)
    ax.set_ylabel('Peak absolute correlation', fontsize=12)
    ax.set_title(f'Traces vs correlation: correct key vs all wrong keys '
                 f'(coefficient {key_ind})', fontsize=13)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    plt.tight_layout()

    out = f'traces_vs_correlation_key{key_ind}.png'
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[Q5a] Saved → {out}")


def main():
    if len(sys.argv) < 4:
        print("Usage: python3 q5a_plot.py polynomials.csv power_traces.csv CS23B025_key.txt")
        sys.exit(1)

    poly_coeffs   = np.loadtxt(sys.argv[1], delimiter=',')
    traces        = np.loadtxt(sys.argv[2], delimiter=',')
    recovered_key = load_key(sys.argv[3])

    print(f"polynomials: {poly_coeffs.shape}  traces: {traces.shape}")

    for key_ind in [0, 1, 2, 3]:
        plot_traces_corl(poly_coeffs, traces, recovered_key, key_ind=key_ind)


if __name__ == '__main__':
    main()