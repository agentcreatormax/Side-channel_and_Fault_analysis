import sys
import numpy as np
import re
import os
from collections import deque
from time import time

#other metrics
from metrics import recover_nibble_correlations_hd
from metrics import recover_nibble_correlations_mi
from metrics import recover_nibble_correlations_kl
from metrics import recover_nibble_correlations_ks

# ---------- PRESENT constants ----------
SBOX = [0xC,0x5,0x6,0xB,0x9,0x0,0xA,0xD,0x3,0xE,0xF,0x8,0x4,0x7,0x1,0x2]
INV_SBOX = [0]*16
for i,v in enumerate(SBOX):
    INV_SBOX[v] = i
HW_4 = np.array([bin(i).count("1") for i in range(16)], dtype=np.uint8)

P = [
 0,16,32,48,1,17,33,49,2,18,34,50,3,19,35,51,
 4,20,36,52,5,21,37,53,6,22,38,54,7,23,39,55,
 8,24,40,56,9,25,41,57,10,26,42,58,11,27,43,59,
 12,28,44,60,13,29,45,61,14,30,46,62,15,31,47,63
]

def permute_u64(src: int) -> int:
    dst = 0
    for i in range(64):
        bit = (src >> (63 - i)) & 1
        dst |= bit << (63 - P[i])
    return dst

# ---------- Pure-Python PRESENT (key schedule + encrypt) ----------
def generate_subkeys_py(key_bytes: bytes):
    if len(key_bytes) != 10:
        raise ValueError("key_bytes must be length 10")
    keyHigh = 0
    for b in key_bytes[:8]:
        keyHigh = (keyHigh << 8) | int(b)
    keyLow = (int(key_bytes[8]) << 8) | int(key_bytes[9])

    sub = [0]*32
    sub[0] = int(keyHigh)
    for i in range(1, 32):
        t1 = keyHigh
        t2 = keyLow
        # rotate left 61 bits across 80-bit key
        keyHigh = ((keyHigh << 61) & ((1<<64)-1)) | ((t2 << 45) & ((1<<64)-1)) | (t1 >> 19)
        keyLow = (t1 >> 3) & 0xFFFF
        # S-box on top nibble
        top = (keyHigh >> 60) & 0xF
        keyHigh = (keyHigh & 0x0FFFFFFFFFFFFFFF) | (SBOX[top] << 60)
        # xor round counter
        keyLow ^= ((i & 0x01) << 15)
        keyHigh ^= (i >> 1)
        sub[i] = int(keyHigh)
    return sub

def present_encrypt_py(plain_block: bytes, key_bytes: bytes) -> bytes:
    if len(plain_block) != 8 or len(key_bytes) != 10:
        raise ValueError("plain_block must be 8 bytes and key_bytes 10 bytes")
    sub = generate_subkeys_py(key_bytes)
    state = 0
    for b in plain_block:
        state = (state << 8) | int(b)
    for i in range(31):
        state ^= sub[i]
        new_state = 0
        for j in range(8):
            b = (state >> (56 - 8*j)) & 0xFF
            n1 = SBOX[(b >> 4) & 0xF]
            n2 = SBOX[b & 0xF]
            new_state = (new_state << 4) | (n1 & 0xF)
            new_state = (new_state << 4) | (n2 & 0xF)
        state = permute_u64(new_state)
    state ^= sub[31]
    out = bytes(((state >> (8*(7-i))) & 0xFF) for i in range(8))
    return out

# ---------- Vectorized CPA to get nibble correlations ----------
def recover_nibble_correlations_hw(plaintexts: np.ndarray, traces: np.ndarray, model='HW'):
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
        inputs = (guesses ^ p_nibbles[None, :]) & 0xF
        sbox_out = np.take(np.array(SBOX, dtype=np.uint8), inputs)  

        if model.upper() == 'HW':
            predicted = HW_4[sbox_out]   
        else:
            predicted = HW_4[inputs ^ sbox_out]

        pred_mean = predicted.mean(axis=1, keepdims=True)
        pred_centered = predicted - pred_mean
        pred_std = predicted.std(axis=1, ddof=0)
        pred_std[pred_std == 0] = 1.0

        numerator = pred_centered @ traces_centered    
        denom = (pred_std[:, None] * traces_std[None, :])  

        corr = numerator / (denom * N)   

        scores[k, :] = np.max(np.abs(corr), axis=1)
    return scores


# ---------- BFS search in rank space ----------
def check_key(curr_key64, plaintexts, ciphertexts):
    # use only first plaintext/ciphertext pair for speed
    pt = bytes(plaintexts[0].tolist())
    ct = bytes(ciphertexts[0].tolist())

    # extract first 8 bytes from round key
    key_high_bytes = [(curr_key64 >> (8*(7-i))) & 0xFF for i in range(8)]

    for keylow in range(1 << 16):

        key_bytes = bytes(key_high_bytes + [
            (keylow >> 8) & 0xFF,
            keylow & 0xFF
        ])
        # encrypt plaintext
        ct_calc = present_encrypt_py(pt, key_bytes)

        # check match
        if ct_calc == ct:
            master_key = (curr_key64 << 16) | keylow
            return master_key

    return -1

def bfs_search_from_ranks(corr_scores, plaintexts, ciphertexts):

    count = 0
    # rank guesses for each nibble
    ranks = [np.argsort(corr_scores[n])[::-1] for n in range(16)]
    start = tuple([0]*16)
    q = deque([start])
    visited = {start}
    while q:
        curr_ranks = q.popleft()
        # construct round key from ranks
        curr_key = 0
        for i in range(16):
            kg = int(ranks[i][curr_ranks[i]])   # numpy -> python int
            curr_key = (curr_key << 4) | kg
        # check candidate round key
        res = check_key(curr_key, plaintexts, ciphertexts)
        count += 1
        if res != -1:
            return curr_key, res
        # generate neighbors
        for n in range(16):
            if curr_ranks[n] < 15:
                child = list(curr_ranks)
                child[n] += 1
                child = tuple(child)
                if child not in visited:
                    q.append(child)
                    visited.add(child)
    return None, None

# ---------- Small helper formatting ----------
def u64_to_hex(x):
    return format(x, '016X')

def u80_to_hex(x):
    return format(x, '020X')

# ---------- Main ----------
def main():
    if len(sys.argv) < 3:
        sys.exit(1)

    pt_file = sys.argv[1]
    traces_file = sys.argv[2]
    group = re.search(r'group(\d+)', pt_file).group(1)
    ct_file = f"present_ciphertext_group{group}.npy"

    plaintexts = np.load(pt_file)
    traces = np.load(traces_file)
    ciphertexts = np.load(ct_file)

    t0 = time()
    corr_scores = recover_nibble_correlations_hw(plaintexts, traces)
    # corr_scores = recover_nibble_correlations_hd(plaintexts, traces)
    # corr_scores = recover_nibble_correlations_kl(plaintexts, traces)
    # corr_scores = recover_nibble_correlations_mi(plaintexts, traces)
    # corr_scores = recover_nibble_correlations_ks(plaintexts, traces)

    # print best nibble guesses
    best_nibbles = [int(np.argmax(corr_scores[i])) for i in range(16)]
    round_key_guess = 0
    for x in best_nibbles:
        round_key_guess = (round_key_guess << 4) | x

    # BFS search using ranked guesses, with brute-force tail per candidate
    rk, master_bytes = bfs_search_from_ranks(corr_scores, plaintexts, ciphertexts)
    print(f"{u64_to_hex(rk)} {u80_to_hex(master_bytes)}")

if __name__ == "__main__":
    main()
