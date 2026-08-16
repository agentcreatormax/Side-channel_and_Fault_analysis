import numpy as np
HW_4 = np.array([bin(i).count("1") for i in range(16)], dtype=np.uint8)
SBOX = [0xC,0x5,0x6,0xB,0x9,0x0,0xA,0xD,0x3,0xE,0xF,0x8,0x4,0x7,0x1,0x2]
INV_SBOX = [0]*16

def recover_nibble_correlations_hd(plaintexts: np.ndarray, traces: np.ndarray):
    """Return correlation scores array shape (16,16) using Hamming Distance leakage model."""

    N, T = traces.shape
    assert plaintexts.shape[0] == N and plaintexts.shape[1] == 8

    traces = traces.astype(np.float64)
    traces_mean = traces.mean(axis=0)
    traces_centered = traces - traces_mean
    traces_std = traces.std(axis=0, ddof=0)
    traces_std[traces_std == 0] = 1.0

    scores = np.zeros((16,16), dtype=np.float64)

    for k in range(16):

        byte_idx = k // 2
        is_upper = (k % 2 == 0)

        if is_upper:
            p_nibbles = (plaintexts[:, byte_idx] >> 4) & 0xF
        else:
            p_nibbles = plaintexts[:, byte_idx] & 0xF

        p_nibbles = p_nibbles.astype(np.uint8)

        guesses = np.arange(16, dtype=np.uint8)[:, None]

        # intermediate value
        inputs = (guesses ^ p_nibbles[None, :]) & 0xF

        # Sbox output
        sbox_out = np.take(np.array(SBOX, dtype=np.uint8), inputs)

        # ---------------------------
        # Hamming Distance model
        # ---------------------------
        predicted = HW_4[inputs ^ sbox_out]

        pred_mean = predicted.mean(axis=1, keepdims=True)
        pred_centered = predicted - pred_mean
        pred_std = predicted.std(axis=1, ddof=0)
        pred_std[pred_std == 0] = 1.0

        numerator = pred_centered @ traces_centered
        denom = pred_std[:, None] * traces_std[None, :]

        # Pearson correlation
        corr = numerator / (denom * N)

        scores[k, :] = np.max(np.abs(corr), axis=1)

    return scores

def recover_nibble_correlations_mi(plaintexts: np.ndarray, traces: np.ndarray):

    N, T = traces.shape
    scores = np.zeros((16,16))

    for k in range(16):

        byte_idx = k // 2
        is_upper = (k % 2 == 0)

        if is_upper:
            p_nibbles = (plaintexts[:, byte_idx] >> 4) & 0xF
        else:
            p_nibbles = plaintexts[:, byte_idx] & 0xF

        guesses = np.arange(16)[:,None]
        inputs = (guesses ^ p_nibbles[None,:]) & 0xF
        sbox_out = np.take(np.array(SBOX), inputs)

        predicted = HW_4[sbox_out]

        for g in range(16):

            leak = predicted[g]

            best_mi = 0

            for t in range(T):

                trace_vals = traces[:,t]

                joint_hist,_,_ = np.histogram2d(
                    leak,
                    trace_vals,
                    bins=20
                )

                joint = joint_hist / np.sum(joint_hist)

                px = np.sum(joint,axis=1)
                py = np.sum(joint,axis=0)

                mi = 0
                for i in range(len(px)):
                    for j in range(len(py)):
                        if joint[i,j] > 0:
                            mi += joint[i,j] * np.log(
                                joint[i,j] /
                                (px[i]*py[j] + 1e-12)
                            )

                best_mi = max(best_mi,abs(mi))

            scores[k][g] = best_mi

    return scores

def recover_nibble_correlations_kl(plaintexts: np.ndarray, traces: np.ndarray):

    N, T = traces.shape
    scores = np.zeros((16,16))

    for k in range(16):

        byte_idx = k // 2
        is_upper = (k % 2 == 0)

        if is_upper:
            p_nibbles = (plaintexts[:, byte_idx] >> 4) & 0xF
        else:
            p_nibbles = plaintexts[:, byte_idx] & 0xF

        guesses = np.arange(16)[:,None]
        inputs = (guesses ^ p_nibbles[None,:]) & 0xF
        sbox_out = np.take(np.array(SBOX), inputs)

        predicted = HW_4[sbox_out]

        for g in range(16):

            leak = predicted[g]
            best_kl = 0

            for t in range(T):

                trace_vals = traces[:,t]

                overall,_ = np.histogram(trace_vals,bins=30)
                overall = overall + 1e-9
                overall = overall / np.sum(overall)

                kl_total = 0

                for v in np.unique(leak):

                    group = trace_vals[leak == v]

                    if len(group) < 5:
                        continue

                    hist,_ = np.histogram(group,bins=30)
                    hist = hist + 1e-9
                    hist = hist / np.sum(hist)

                    kl = np.sum(hist * np.log(hist / overall))
                    kl_total += kl

                best_kl = max(best_kl,abs(kl_total))

            scores[k][g] = best_kl

    return scores

def recover_nibble_correlations_ks(plaintexts: np.ndarray, traces: np.ndarray):

    N, T = traces.shape
    scores = np.zeros((16,16))

    for k in range(16):

        byte_idx = k // 2
        is_upper = (k % 2 == 0)

        if is_upper:
            p_nibbles = (plaintexts[:, byte_idx] >> 4) & 0xF
        else:
            p_nibbles = plaintexts[:, byte_idx] & 0xF

        guesses = np.arange(16)[:,None]
        inputs = (guesses ^ p_nibbles[None,:]) & 0xF
        sbox_out = np.take(np.array(SBOX), inputs)

        predicted = HW_4[sbox_out]

        for g in range(16):

            leak = predicted[g]
            best_ks = 0

            for t in range(T):

                trace_vals = traces[:,t]

                median = np.median(leak)

                g1 = trace_vals[leak <= median]
                g2 = trace_vals[leak > median]

                if len(g1) == 0 or len(g2) == 0:
                    continue

                g1 = np.sort(g1)
                g2 = np.sort(g2)

                data = np.sort(np.concatenate([g1,g2]))

                cdf1 = np.searchsorted(g1,data,side='right')/len(g1)
                cdf2 = np.searchsorted(g2,data,side='right')/len(g2)

                ks = np.max(np.abs(cdf1 - cdf2))

                best_ks = max(best_ks,ks)

            scores[k][g] = best_ks

    return scores