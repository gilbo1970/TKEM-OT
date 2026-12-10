"""
H2 (exact decryption-failure probability) and H4 (coalition security, more attacks) for
threshold one-time ML-KEM keys.

H2: exact distribution of the decryption noise, Kyber-team style:
      N = e^T r - s^T (e1 + du_err) + e2 + dv_err
    s, e = sum of M i.i.d. components drawn from chi (the threshold key), r ~ CBD(eta1),
    e1, e2 ~ CBD(eta2) (the unmodified ML-KEM sender), du_err/dv_err = exact compression errors.
    p_fail(msg) <= 256 * P(|N| > q/4)   (union bound, as in the Kyber/ML-KEM spec)
    Validated by reproducing the published figures for ML-KEM-512/768/1024.
H4: an outsider faces MLWE with s,e ~ sum of M chi; a coalition of t-1 parties faces MLWE with
    s,e ~ ONE chi component (it knows the other M-1). Attacks estimated (core-SVP, 0.292*beta):
      primal uSVP (2016 estimate), dual (Alkim et al. style), and a sparse-secret hybrid that
      guesses k coordinates are zero and runs primal in dimension n-k.
"""
import numpy as np, math, itertools, json
from math import comb
import tkem as K

Q = 3329

class Dist:
    def __init__(s, lo, p): s.lo, s.p = lo, np.asarray(p, dtype=np.float64)
    @staticmethod
    def from_dict(d):
        lo, hi = min(d), max(d); p = np.zeros(hi - lo + 1)
        for k, v in d.items(): p[k - lo] += v
        return Dist(lo, p)
    def conv(s, o, clip=2 * Q):
        p = np.convolve(s.p, o.p); lo = s.lo + o.lo
        if lo < -clip:
            cut = -clip - lo; p = p[cut:]; lo = -clip
        if lo + len(p) - 1 > clip: p = p[:clip - lo + 1]
        return Dist(lo, p)
    def power(s, k):
        res, base = Dist(0, [1.0]), s
        while k:
            if k & 1: res = res.conv(base)
            k >>= 1
            if k: base = base.conv(base)
        return res
    def tail(s, thr):   # P(|X| > thr)
        xs = np.arange(s.lo, s.lo + len(s.p)); return float(s.p[np.abs(xs) > thr].sum())
    def var(s):
        xs = np.arange(s.lo, s.lo + len(s.p)); return float((s.p * xs ** 2).sum())

def cbd(eta): return Dist.from_dict({x: comb(2 * eta, eta + x) / 4 ** eta for x in range(-eta, eta + 1)})
def ternary(p): return Dist.from_dict({-1: p, 0: 1 - 2 * p, 1: p})

def product(a, b):
    d = {}
    for i, pa in enumerate(a.p):
        if pa == 0: continue
        for j, pb in enumerate(b.p):
            if pb == 0: continue
            z = (a.lo + i) * (b.lo + j); d[z] = d.get(z, 0) + pa * pb
    return Dist.from_dict(d)

def comp_err(d):
    cnt = {}
    for x in range(Q):
        y = ((x << d) + Q // 2) // Q % (1 << d); xr = (y * Q + (1 << (d - 1))) >> d
        e = (xr - x) % Q; e = e - Q if e > Q // 2 else e; cnt[e] = cnt.get(e, 0) + 1
    return Dist.from_dict({k: v / Q for k, v in cnt.items()})

LEVELS = {512: dict(k=2, eta1=3, eta2=2, du=10, dv=4), 768: dict(k=3, eta1=2, eta2=2, du=10, dv=4),
          1024: dict(k=4, eta1=2, eta2=2, du=11, dv=5)}

def fail_log2(level, key_dist):
    L = LEVELS[level]; n = 256 * L["k"]
    r = cbd(L["eta1"]); e1 = cbd(L["eta2"]); e2 = cbd(L["eta2"])
    t1 = product(key_dist, r).power(n)
    t2 = product(key_dist, e1.conv(comp_err(L["du"]))).power(n)
    N = t1.conv(t2).conv(e2).conv(comp_err(L["dv"]))
    pt = N.tail(Q // 4)
    return (math.log2(256 * pt) if pt > 0 else -999.0), math.sqrt(N.var())

def sum_of(chi, M):
    return chi.power(M)

# ---------------- H4 estimators ----------------
def dual_bits(n, q, sigma):
    best = 1e9
    for m in range(max(64, n // 4), n + 1, max(16, n // 48)):
        d = m + n
        for b in range(100, d, 5):
            dl = K._delta(b); ell = dl ** (d - 1) * q ** (n / d)
            tau = ell * sigma / q; eps = 4 * math.exp(-2 * math.pi ** 2 * tau ** 2)
            if eps <= 0: continue
            le = math.log2(eps); cost = 0.292 * b + max(0.0, -2 * le - 0.2075 * b)
            best = min(best, cost)
    return best

def zero_guess_bits(n, q, sigma, p_zero, step=16):
    """guess k secret (or error) coordinates are 0, solve dimension n-k by primal."""
    best = (K.primal_bits(n, q, sigma), 0)
    if p_zero >= 1: return best
    for k in range(step, n // 2, step):
        c = K.primal_bits(n - k, q, sigma) + k * (-math.log2(p_zero))
        if c < best[0]: best = (c, k)
    return best

def security(n, q, chi_var, p_zero):
    s = math.sqrt(chi_var)
    pr = K.primal_bits(n, q, s); du = dual_bits(n, q, s); zg, kz = zero_guess_bits(n, q, s, p_zero)
    return dict(primal=round(pr, 1), dual=round(du, 1), zero_guess=round(zg, 1), zero_guess_k=kz,
                min=round(min(pr, du, zg), 1))

def chi_info(name):
    if name == "cbd1": return cbd(1), 0.5, 0.5
    if name == "cbd2": return cbd(2), 1.0, 6 / 16
    p = name / 256; return ternary(p), 2 * p, 1 - 2 * p

if __name__ == "__main__":
    out = {}
    # validation against published ML-KEM numbers (FIPS 203 / Kyber spec: 2^-138.8, 2^-164.8, 2^-174.8)
    val = {}
    for lv in (512, 768, 1024):
        L = LEVELS[lv]; f, sd = fail_log2(lv, cbd(L["eta1"])); val[lv] = round(f, 1)
    out["validation_mlkem_fail_log2"] = val; print("validation (expect -138.8, -164.8, -174.8):", val)

    ref = {lv: security(256 * LEVELS[lv]["k"], Q, LEVELS[lv]["eta1"] / 2, chi_info("cbd2")[2] if LEVELS[lv]["eta1"] == 2 else 20 / 64)
           for lv in (512, 768, 1024)}
    out["reference_security"] = ref; print("reference security:", ref)

    rows = []
    configs = [(3, 2), (5, 3), (7, 4)]
    chis = ["cbd1", 6, 10, 13, 20, 32, 48]
    for lv in (768, 1024):
        n_dim = 256 * LEVELS[lv]["k"]
        sec_cache = {}
        for chi in chis:
            dist, var_c, pz = chi_info(chi)
            sec_cache[chi] = security(n_dim, Q, var_c, pz)
        for (nn, tt) in configs:
            M = comb(nn, tt - 1)
            for chi in chis:
                dist, var_c, pz = chi_info(chi)
                f, sd = fail_log2(lv, sum_of(dist, M))
                sc = sec_cache[chi]
                rows.append(dict(level=lv, n=nn, t=tt, M=M, chi=("CBD1" if chi == "cbd1" else f"ternary {chi}/256"),
                                 var_c=round(var_c, 3), noise_sd=round(sd, 1), fail_log2=round(f, 1),
                                 coalition_primal=sc["primal"], coalition_dual=sc["dual"],
                                 coalition_zero_guess=sc["zero_guess"], coalition_min=sc["min"]))
                print(rows[-1])
    out["grid"] = rows
    json.dump(out, open("h2h4_results.json", "w"), indent=1)
