import argparse
import ast
import time

import numpy as np


Q = 3329
KEY_SCALE = 767
INV_KEY_SCALE = pow(KEY_SCALE, -1, Q)  # 2704
QINV = 62209  # Kyber Montgomery constant: q^{-1} mod 2^16


def load_partial_secret(path: str = "partial_secret_key.txt") -> np.ndarray:
	with open(path, "r", encoding="ascii") as f:
		data = ast.literal_eval(f.read().strip())
	return np.array(data, dtype=np.int64) % Q


def peak_corr_per_guess(hw: np.ndarray, traces: np.ndarray) -> np.ndarray:
	"""Return peak absolute Pearson correlation for each key guess."""
	mean_traces = traces - np.mean(traces, axis=0)
	traces_ss = np.sum(mean_traces**2, axis=0)

	mean_hw = hw - np.mean(hw, axis=0)
	hw_ss = np.sum(mean_hw**2, axis=0)

	num = np.dot(mean_traces.T, mean_hw)
	den = np.sqrt(np.outer(traces_ss, hw_ss))

	with np.errstate(divide="ignore", invalid="ignore"):
		corr = np.nan_to_num(num / den)

	return np.max(np.abs(corr), axis=0)


def montgomery_intermediate_hw(coef_col: np.ndarray, inter_name: str) -> np.ndarray:
	"""
	Build HW leakage matrix for one intermediate among m0/m1/m2/m3.
	Shapes:
	  coef_col: (N,)
	  output hw: (N, Q)
	"""
	guesses = np.arange(Q, dtype=np.int64).reshape(1, -1)
	t = coef_col.reshape(-1, 1).astype(np.int64) * guesses

	m0 = (t & 0xFFFF).astype(np.uint32)
	m1 = ((t >> 16) & 0xFFFF).astype(np.uint32)
	m2 = ((m0.astype(np.uint64) * QINV) & 0xFFFF).astype(np.uint32)
	m3 = (((t - m2.astype(np.int64) * Q) >> 16) & 0xFFFF).astype(np.uint32)

	if inter_name == "m0":
		target = m0
	elif inter_name == "m1":
		target = m1
	elif inter_name == "m2":
		target = m2
	elif inter_name == "m3":
		target = m3
	else:
		raise ValueError(f"unknown intermediate: {inter_name}")

	return np.bitwise_count(target).astype(np.float32)


def evaluate_intermediate(
	poly_coeffs: np.ndarray,
	traces: np.ndarray,
	correct_real: np.ndarray,
	inter_name: str,
	coeff_count: int,
) -> dict:
	"""Run CPA for one intermediate and summarize performance."""
	t0 = time.time()
	top1_matches = 0
	ranks = []
	correct_peaks = []

	for i in range(coeff_count):
		coef_col = poly_coeffs[:, i]
		hw = montgomery_intermediate_hw(coef_col, inter_name)
		peaks = peak_corr_per_guess(hw, traces)

		correct_hyp = int((int(correct_real[i]) * INV_KEY_SCALE) % Q)
		ranked = np.argsort(peaks)[::-1]
		best_hyp = int(ranked[0])

		rank = int(np.where(ranked == correct_hyp)[0][0])
		ranks.append(rank)
		correct_peaks.append(float(peaks[correct_hyp]))

		if best_hyp == correct_hyp:
			top1_matches += 1

	elapsed = time.time() - t0
	return {
		"intermediate": inter_name,
		"top1_matches": top1_matches,
		"coeff_count": coeff_count,
		"avg_rank": float(np.mean(ranks)),
		"median_rank": float(np.median(ranks)),
		"avg_correct_peak": float(np.mean(correct_peaks)),
		"time_sec": float(elapsed),
	}


def compare_intermediates(
	poly_path: str,
	trace_path: str,
	coeff_count: int = 64,
	save_path: str = "5b_results.txt",
) -> list:
	poly_coeffs = np.loadtxt(poly_path, delimiter=",", dtype=np.int64)
	traces = np.loadtxt(trace_path, delimiter=",", dtype=np.float32)
	correct_real = load_partial_secret()

	coeff_count = min(coeff_count, poly_coeffs.shape[1], correct_real.shape[0])

	print(f"poly_coeffs.shape: {poly_coeffs.shape}")
	print(f"traces.shape: {traces.shape}")
	print(f"evaluating first {coeff_count} coefficients with known ground truth")

	results = []
	for inter_name in ["m0", "m1", "m2", "m3"]:
		print(f"running CPA for {inter_name} ...")
		res = evaluate_intermediate(poly_coeffs, traces, correct_real, inter_name, coeff_count)
		results.append(res)

	results.sort(key=lambda x: (x["top1_matches"], -x["avg_rank"], x["avg_correct_peak"]), reverse=True)

	lines = []
	lines.append("CPA on Montgomery intermediates (HW leakage model)")
	lines.append("====================================================")
	lines.append("intermediate | top1_matches | avg_rank | median_rank | avg_correct_peak | time_sec")
	for r in results:
		lines.append(
			f"{r['intermediate']:>11} | "
			f"{r['top1_matches']:>12}/{r['coeff_count']:<3} | "
			f"{r['avg_rank']:>8.2f} | "
			f"{r['median_rank']:>11.2f} | "
			f"{r['avg_correct_peak']:>16.6f} | "
			f"{r['time_sec']:>7.2f}"
		)

	report = "\n".join(lines)
	print("\n" + report)

	with open(save_path, "w", encoding="ascii") as f:
		f.write(report + "\n")
	print(f"\nSaved comparison report to {save_path}")

	return results


def main():
	parser = argparse.ArgumentParser(
		description="CPA with HW leakage model on Montgomery intermediates m0/m1/m2/m3"
	)
	parser.add_argument("poly_path", nargs="?", default="polynomials.csv")
	parser.add_argument("trace_path", nargs="?", default="power_traces.csv")
	parser.add_argument("--coeff-count", type=int, default=64)
	parser.add_argument("--save", default="5b_results.txt")
	args = parser.parse_args()

	compare_intermediates(
		poly_path=args.poly_path,
		trace_path=args.trace_path,
		coeff_count=args.coeff_count,
		save_path=args.save,
	)


if __name__ == "__main__":
	main()