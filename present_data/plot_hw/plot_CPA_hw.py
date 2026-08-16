import numpy as np
import matplotlib.pyplot as plt

# import CPA function
from CS23B025 import recover_nibble_correlations_hw

# -------------------------------
# Load dataset
# -------------------------------

pt = np.load("present_plaintext_group1.npy")
traces = np.load("present_traces_group1.npy")

# pt = np.load("present_plaintext_group2.npy")
# traces = np.load("present_traces_group2.npy")

# -------------------------------
# Correct round key
# -------------------------------

ROUND_KEY = 0x3A94D61F77C28B5E   # dataset 1
# ROUND_KEY = 0x0123456789ABCDEF   # dataset 2

# choose nibble to analyze
nibble = 0

byte_index = nibble // 2

correct_guess = (ROUND_KEY >> (4*(15-nibble))) & 0xF
wrong_guess = (correct_guess + 1) % 16

print("Correct guess:", hex(correct_guess))
print("Wrong guess:", hex(wrong_guess))

trace_counts = []
correct_corr = []
wrong_corr = []

max_traces = pt.shape[0]

# --------------------------------
# interval = 1000 traces
# --------------------------------

for N in range(0, max_traces + 1, 1000):

    trace_counts.append(N)

    print("Running CPA with", N, "traces")

    scores = recover_nibble_correlations_hw(
        pt[:N],
        traces[:N],
        model='HW'
    )

    correct_corr.append(scores[nibble][correct_guess])
    wrong_corr.append(scores[nibble][wrong_guess])

# --------------------------------
# Plot graph
# --------------------------------

plt.figure(figsize=(8,5))

plt.plot(trace_counts, correct_corr, label="Correct Key", linewidth=2)
plt.plot(trace_counts, wrong_corr, label="Wrong Key", linewidth=2)

plt.xlabel("Number of Traces")
plt.ylabel("Correlation Score")
plt.title("CPA Correlation Convergence")

plt.legend()
plt.grid()

plt.show()