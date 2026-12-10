"""
Toy threshold Kyber-style KEM (CPA layer only) — exploratory, NOT secure code.

Model
  keygen:  b = A s + e                     (module-LWE, ring Z_q[x]/(x^256+1), rank kk)
  enc:     u = A^T r + e1,  v = b^T r + e2 + round(q/2) m
  dec:     w = v - u^T s  = N + round(q/2) m,   N = e^T r - s^T e1 + e2 (+ compression)
Threshold
  s is Shamir/Blakley-shared over Z_q among n parties, threshold t.
  party i returns  d_i = u^T (lambda_i s_i) + E_i,   E_i ~ Gaussian(sigma_f)   ("flooding")
  combiner:  w = v - sum d_i
Questions
  E1 baseline noise of the scheme
  E2 does linear sharing work natively? does the ORDER of flooding vs Lagrange matter?
  E3 how much flooding fits inside Kyber's q=3329?
  E4 how much flooding is NEEDED to hide each party's partial decryption, and what q / n / sizes follow
  E5 lever: fewer decryptions per key (key rotation per epoch) -> smaller parameters
"""
import numpy as np, math, time, sys, json
rng = np.random.default_rng(12345)
NR = 256

# ---------------- ring arithmetic (exact, int64 + limb split) ----------------
def _conv(a, b, q):
    c = np.convolve(a, b)
    r = c[:NR].copy(); r[:NR - 1] -= c[NR:]
    return r % q

def polymul(a, b, q):
    """negacyclic product of residues mod q, exact for q < 2^40"""
    b = b % q; a = a % q
    if q < 2 ** 20:
        return _conv(a, b, q)
    out = np.zeros(NR, dtype=object); j = 0
    while True:
        limb = (b >> (12 * j)) & 0xFFF
        if j > 0 and not limb.any() and (b >> (12 * j)).max() == 0: break
        part = _conv(a, limb, q).astype(object)
        out = (out + part * pow(2, 12 * j, q)) % q
        j += 1
        if (b >> (12 * j)).max() == 0: break
    return out.astype(np.int64)

def vecdot(U, S, q):
    acc = np.zeros(NR, dtype=np.int64)
    for u, s in zip(U, S): acc = (acc + polymul(u, s, q)) % q
    return acc

def matvec(A, S, q, transpose=False):
    kk = len(S)
    return [vecdot([A[j][i] if transpose else A[i][j] for j in range(kk)], S, q) for i in range(kk)]

def cbd(eta, size=NR):
    return (rng.integers(0, 2, (size, eta)).sum(1) - rng.integers(0, 2, (size, eta)).sum(1)).astype(np.int64)

def center(x, q):
    x = x % q
    return np.where(x > q // 2, x - q, x)

def compress(x, d, q):
    return np.floor((x.astype(np.float64) * (2 ** d) / q) + 0.5).astype(np.int64) % (2 ** d)

def decompress(y, d, q):
    return np.floor(y.astype(np.float64) * q / (2 ** d) + 0.5).astype(np.int64) % q

# ---------------- scheme ----------------
class Params:
    def __init__(s, kk, q, eta1, eta2, du, dv):
        s.kk, s.q, s.eta1, s.eta2, s.du, s.dv = kk, q, eta1, eta2, du, dv

def keygen(P):
    q = P.q
    A = [[rng.integers(0, q, NR, dtype=np.int64) for _ in range(P.kk)] for _ in range(P.kk)]
    s = [cbd(P.eta1) for _ in range(P.kk)]; e = [cbd(P.eta1) for _ in range(P.kk)]
    b = [(x + y) % q for x, y in zip(matvec(A, s, q), e)]
    return A, b, s, e

def encrypt(P, A, b, m):
    q = P.q
    r = [cbd(P.eta1) for _ in range(P.kk)]; e1 = [cbd(P.eta2) for _ in range(P.kk)]; e2 = cbd(P.eta2)
    u = [(x + y) % q for x, y in zip(matvec(A, r, q, transpose=True), e1)]
    v = (vecdot(b, r, q) + e2 + ((q + 1) // 2) * m) % q
    if P.du: u = [decompress(compress(x, P.du, q), P.du, q) for x in u]
    if P.dv: v = decompress(compress(v, P.dv, q), P.dv, q)
    return u, v

def decode(w, q):
    wc = center(w, q)
    return (np.abs(wc) > q // 4).astype(np.int64)

def noise_of(w, m, q):
    return center(w - ((q + 1) // 2) * m, q)

# ---------------- threshold (Shamir == Blakley with Vandermonde rows) ----------------
def share(s, n, t, q):
    coeffs = [[rng.integers(0, q, NR, dtype=np.int64) for _ in s] for _ in range(t - 1)]
    shares = {}
    for i in range(1, n + 1):
        si = []
        for idx, poly in enumerate(s):
            acc = poly.astype(object) % q
            for j, cs in enumerate(coeffs, start=1):
                acc = (acc + cs[idx].astype(object) * pow(i, j, q)) % q
            si.append(acc.astype(np.int64))
        shares[i] = si
    return shares

def lagrange(T, q):
    lam = {}
    for i in T:
        num, den = 1, 1
        for j in T:
            if j != i: num = num * j % q; den = den * (j - i) % q
        lam[i] = num * pow(den, -1, q) % q
    return lam

def gauss(sig):
    return np.rint(rng.normal(0, sig, NR)).astype(np.int64) if sig > 0 else np.zeros(NR, np.int64)

def scal(poly, c, q):
    return ((poly.astype(object) * c) % q).astype(np.int64)

def threshold_decrypt(P, u, v, shares, T, sig_f, order="correct"):
    q = P.q; lam = lagrange(T, q); w = v.copy()
    for i in T:
        if order == "correct":   # convert to additive share first, flood after
            d = (vecdot(u, [scal(x, lam[i], q) for x in shares[i]], q) + gauss(sig_f)) % q
            w = (w - d) % q
        else:                    # flood first, combiner applies Lagrange (naive)
            d = (vecdot(u, shares[i], q) + gauss(sig_f)) % q
            w = (w - scal(d, lam[i], q)) % q
    return w

# ---------------- lattice security estimate (primal uSVP, "2016 estimate", core-SVP) ----------------
def _delta(b):
    return ((math.pi * b) ** (1 / b) * b / (2 * math.pi * math.e)) ** (1 / (2 * (b - 1)))

def primal_bits(n, q, sigma):
    best = 10 ** 9
    for m in range(max(32, n // 8), n + 1, max(8, n // 64)):
        d = n + m + 1
        lo, hi = 60, d
        if not (sigma * math.sqrt(hi) <= _delta(hi) ** (2 * hi - d - 1) * q ** (m / d)): continue
        while lo < hi:
            mid = (lo + hi) // 2
            if sigma * math.sqrt(mid) <= _delta(mid) ** (2 * mid - d - 1) * q ** (m / d): hi = mid
            else: lo = mid + 1
        best = min(best, lo)
    return 0.292 * best

def next_prime(x):
    x = int(x) | 1
    def isp(z):
        if z < 2: return False
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if z % p == 0: return z == p
        d, s = z - 1, 0
        while d % 2 == 0: d //= 2; s += 1
        for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            y = pow(a, d, z)
            if y in (1, z - 1): continue
            for _ in range(s - 1):
                y = y * y % z
                if y == z - 1: break
            else: return False
        return True
    while not isp(x): x += 2
    return x

def main():
    out = {}
    q0 = 3329
    K512 = Params(2, q0, 3, 2, 10, 4)

    # E1 baseline noise
    A, b, s, e = keygen(K512); Ns = []; fails = 0
    for _ in range(300):
        m = rng.integers(0, 2, NR, dtype=np.int64)
        u, v = encrypt(K512, A, b, m)
        w = (v - vecdot(u, s, q0)) % q0
        fails += int((decode(w, q0) != m).sum()); Ns.append(noise_of(w, m, q0))
    Ns = np.concatenate(Ns)
    out["E1"] = dict(std=float(Ns.std()), max=int(np.abs(Ns).max()), bit_errors=fails, bits=300 * NR, q_over_4=q0 // 4)
    print("E1 baseline Kyber512-like:", out["E1"])

    # E2 correctness & ordering, t=3 of n=5
    sh = share(s, 5, 3, q0); res = {}
    for order in ("correct", "naive"):
        errs = 0
        for _ in range(40):
            m = rng.integers(0, 2, NR, dtype=np.int64); u, v = encrypt(K512, A, b, m)
            w = threshold_decrypt(K512, u, v, sh, [1, 3, 5], 20, order)
            errs += int((decode(w, q0) != m).sum())
        res[order] = errs / (40 * NR)
    # also: k-1 shares alone give garbage
    m = rng.integers(0, 2, NR, dtype=np.int64); u, v = encrypt(K512, A, b, m)
    w = threshold_decrypt(K512, u, v, sh, [2, 4], 0, "correct")
    res["two_of_three_parties_BER"] = float((decode(w, q0) != m).mean())
    out["E2"] = res; print("E2 threshold (t=3,n=5, sigma_f=20) bit-error rate:", res)

    # E3 max flooding inside q=3329
    E3 = []
    for sig in (50, 100, 150, 200, 250, 300):
        errs = 0
        for _ in range(25):
            m = rng.integers(0, 2, NR, dtype=np.int64); u, v = encrypt(K512, A, b, m)
            w = threshold_decrypt(K512, u, v, sh, [1, 2, 3], sig)
            errs += int((decode(w, q0) != m).sum())
        E3.append((sig, errs / (25 * NR)))
    out["E3"] = E3; print("E3 sigma_f -> BER at q=3329, t=3:", E3)

    # E4/E5 required parameters
    z = 13.5                         # Gaussian tail for ~2^-128 failure per message
    sig_s = math.sqrt(2 / 2)         # CBD eta=2 -> std 1
    target = primal_bits(512, 3329, math.sqrt(3 / 2))
    out["kyber512_estimate_bits"] = target
    print(f"calibration: Kyber512 primal core-SVP by this estimator = {target:.1f} bits")

    def std_N(kk):                   # e^T r - s^T e1 + e2, eta=2 everywhere, x2 var for u-compression budget
        v_ = 2 * kk * NR * sig_s ** 4 + sig_s ** 2
        return math.sqrt(2 * v_)

    def design(Q, t, mode="renyi"):
        for kk in range(2, 33):
            sN = std_N(kk)
            if mode == "renyi": sf = sN * math.sqrt(NR * Q)
            else:               sf = sN * NR * Q * 2 ** 40
            qmin = 4 * z * math.sqrt(t * sf ** 2 + sN ** 2) / (1 - 1 / 8)
            q = next_prime(qmin); lq = math.log2(q)
            bits = primal_bits(kk * NR, q, sig_s)
            if bits >= target:
                du = max(1, math.ceil(math.log2(q * sig_s * math.sqrt(kk * NR) / (2 * math.sqrt(3) * std_N(kk) / math.sqrt(2)))))
                du = min(du, math.ceil(lq)); dv = 4
                pk = kk * NR * math.ceil(lq) / 8 + 32
                ct = (kk * NR * du + NR * dv) / 8
                return dict(Q=Q, t=t, mode=mode, kk=kk, n=kk * NR, log2q=round(lq, 1), sigma_f_log2=round(math.log2(sf), 1),
                            bits=round(bits, 1), du=du, pk=int(pk), ct=int(ct), q=q)
        return None

    rows = []
    for Q in (2 ** 10, 2 ** 16, 2 ** 20, 2 ** 24, 2 ** 32, 2 ** 40):
        rows.append(design(Q, 3))
    rows.append(design(2 ** 32, 7))
    rows.append(design(2 ** 32, 3, "statistical"))
    out["E4"] = rows
    print("\nE4/E5 designs (target security = Kyber512 by same estimator):")
    for r in rows: print(r)

    # validate one design empirically: Q=2^20, t=3 of 5
    D = next(r for r in rows if r and r["Q"] == 2 ** 20 and r["mode"] == "renyi" and r["t"] == 3)
    P = Params(D["kk"], D["q"], 2, 2, D["du"], 4)
    t0 = time.time(); A2, b2, s2, e2 = keygen(P); tk = time.time() - t0
    sh2 = share(s2, 5, 3, P.q); sf = 2 ** D["sigma_f_log2"]
    errs = errs_naive = 0; tpd = []; Nv = []
    for _ in range(6):
        m = rng.integers(0, 2, NR, dtype=np.int64)
        P0 = Params(P.kk, P.q, 2, 2, P.du, 0); u0, v0 = encrypt(P0, A2, b2, m)   # intrinsic noise (no v-compression)
        w0 = (v0 - vecdot(u0, s2, P.q)) % P.q; Nv.append(noise_of(w0, m, P.q))
        u, v = encrypt(P, A2, b2, m)
        t1 = time.time(); w = threshold_decrypt(P, u, v, sh2, [2, 4, 5], sf); tpd.append((time.time() - t1) / 3)
        errs += int((decode(w, P.q) != m).sum())
        wn = threshold_decrypt(P, u, v, sh2, [2, 4, 5], sf, "naive"); errs_naive += int((decode(wn, P.q) != m).sum())
    Nv = np.concatenate(Nv)
    out["validate"] = dict(design=D, bit_errors=errs, bits=6 * NR, naive_BER=errs_naive / (6 * NR),
                           N_std_measured=float(Nv.std()), N_std_model=std_N(D["kk"]), sec_per_partial=float(np.mean(tpd)))
    print("\nvalidation of Q=2^20 design:", out["validate"])
    json.dump(out, open("tkem_results.json", "w"), indent=1, default=str)

if __name__ == "__main__":
    main()
