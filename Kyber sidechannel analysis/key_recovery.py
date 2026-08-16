import sys
import numpy as np
import pandas as pd
import time

Q = 3329
N = 256
KEY_SCALE = 767
X = KEY_SCALE  # alias for plotting scripts

REF_BITS = 12
REF_MASK = (1 << REF_BITS) - 1

HW12 = np.array([int(i).bit_count() for i in range(1 << REF_BITS)], dtype=np.uint8)


def preprocess_traces(traces):
    traces = traces.astype(np.float64)
    centered = traces - traces.mean(axis=0, keepdims=True)
    std = np.sqrt(np.sum(centered * centered, axis=0))
    std = np.where(std < 1e-15, 1e-15, std)
    return centered, std


def compute_scores(models, traces_c, traces_std):
    m = models.astype(np.float64)
    m_c = m - m.mean(axis=1, keepdims=True)
    m_std = np.sqrt(np.sum(m_c * m_c, axis=1))
    m_std = np.where(m_std < 1e-15, 1e-15, m_std)
    corr = (m_c @ traces_c) / (m_std[:, None] * traces_std[None, :])
    return np.max(corr, axis=1)

def run_cpa(polynomials, traces):
    traces_c, traces_std = preprocess_traces(traces)
    recovered = []
 
    all_scores = np.zeros((N, Q), dtype=np.float32)
 
    for j in range(N):
        r = polynomials[:, j].astype(np.uint32)
        all_s = np.arange(Q, dtype=np.uint32)
        products = (all_s[:, None] * r[None, :]) % Q
        models = HW12[products.astype(np.uint16) & REF_MASK]
        scores = compute_scores(models, traces_c, traces_std)
 
        all_scores[j] = scores.astype(np.float32)
 
        best = int(np.argmax(scores))
        best_unscaled = int((best * KEY_SCALE) % Q)
        recovered.append(best_unscaled)
 
        print(f"[{j:3d}] key_coeff_in_Montgomery_domain={best:4d}  Actual_key_coeff={best_unscaled:4d}  score={float(scores[best]):.6f}")
 
    np.save("correlation_scores.npy", all_scores)
    return recovered


def main():
    if len(sys.argv) < 3:
        print("Usage: python CS23B025.py poly.csv traces.csv")
        return

    polynomials = pd.read_csv(sys.argv[1], header=None).values
    traces = pd.read_csv(sys.argv[2], header=None).values
    print(f"polynomials: {polynomials.shape}  traces: {traces.shape}")

    recovered = run_cpa(polynomials, traces)

    with open("CS23B025_key.txt", "w") as f:
        f.write("[" + ",".join(map(str, recovered)) + "]")
    print("Output → CS23B025_key.txt")


if __name__ == "__main__":
    main()