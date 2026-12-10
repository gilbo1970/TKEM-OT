"""
H4 verification for TKEM-OT with the official lattice-estimator (malb/lattice-estimator).

Coalition problem (n = 2t-1): t-1 corrupt parties know every component except s_{S*,i}, e_{S*,i}.
After subtracting the known part they face ONE MLWE instance:
    b = A s* + e*,  A in R_q^{k x k},  s*, e* <- chi^{k*256},  chi = ternary, P(+1)=P(-1)=p/256
as plain LWE: n = 256k unknowns, m = 256k samples (one public key), q = 3329.

Usage (needs Sage or passagemath):
    PYTHONPATH=<lattice-estimator checkout> python h4_estimator.py [--quick]
"""
import sys, json, math, time
from functools import partial
from estimator import LWE, ND, RC
from estimator.lwe_primal import primal_usvp, primal_hybrid
from estimator.lwe_dual import dual_hybrid
from sage.all import oo, binomial, RR

Q = 3329
QUICK = "--quick" in sys.argv

# (label, k, p/256, M) - the rows of the parameter table in the spec, with the self-estimator figure
CONFIGS = [
    ("1024 3-of-5 p=16 (recommended)", 4, 16, 10, 177),
    ("768 2-of-3 p=48",                3, 48, 3, 158),
    ("768 3-of-5 p=18",                3, 18, 10, 139),
    ("1024 4-of-7 p=12",               4, 12, 35, 133),
    ("768 3-of-5 p=13 (v1, rejected)", 3, 13, 10, 114),
]


def lwe_params(k, p, hw=None, tag=""):
    n = 256 * k
    if hw is None:
        hw = round(n * 2 * p / 256)                    # expected Hamming weight
    h = hw // 2
    Xs = ND.SparseTernary(h, hw - h, n)                # fixed-weight model of the iid ternary secret
    Xe = ND.SparseTernary(round(n * p / 256), round(n * p / 256), n)  # error: same chi
    return LWE.Parameters(n=n, q=Q, Xs=Xs, Xe=Xe, m=n, tag=tag)


def log2(x):
    return float(RR(x).log(2)) if x != oo else float("inf")


def run_all(params, cost_model, jobs=4):
    """Every attack the estimator has, plus the MITM dual hybrid (guesses values, not only zeros)."""
    extra = [("dual_mitm_hybrid", partial(dual_hybrid, mitm_optimization=True, red_cost_model=cost_model))]
    deny = ("arora-gb", "bkw") if QUICK else ()
    res = LWE.estimate(params, red_cost_model=cost_model, deny_list=deny, add_list=extra, jobs=jobs, quiet=True)
    return {a: dict(rop=log2(r["rop"]), beta=int(r.get("beta", 0)) if r.get("beta") is not None else None,
                    zeta=int(r["zeta"]) if "zeta" in r else None, h1=int(r["h_"]) if "h_" in r else None)
            for a, r in res.items()}


def p_weight_le(n, p, hw):
    """P(Hamming weight of an iid chi vector <= hw) - for the weak-key (low weight) analysis."""
    q = 2 * p / 256
    return sum(binomial(n, w) * RR(q) ** w * RR(1 - q) ** (n - w) for w in range(hw + 1))


out = {"estimator_commit": None, "configs": {}, "calibration": {}, "weak_keys": {}}
try:
    import subprocess, estimator, os
    out["estimator_commit"] = subprocess.check_output(
        ["git", "-C", os.path.dirname(os.path.dirname(estimator.__file__)), "log", "-1", "--format=%h %cd"]).decode().strip()
except Exception:
    pass

MODELS = [("core-SVP (ADPS16, 0.292b)", RC.ADPS16), ("MATZOV (default)", RC.MATZOV)]

# 1) calibration: ML-KEM itself, so the numbers can be compared with the spec's self-estimator (117/181/253)
from estimator import schemes
for name, P in [("ML-KEM-512", schemes.Kyber512), ("ML-KEM-768", schemes.Kyber768), ("ML-KEM-1024", schemes.Kyber1024)]:
    out["calibration"][name] = {}
    for mname, cm in MODELS:
        t0 = time.time()
        r = LWE.estimate(P, red_cost_model=cm, deny_list=("arora-gb", "bkw", "dual", "bdd_mitm_hybrid"), jobs=4, quiet=True)
        out["calibration"][name][mname] = {a: round(log2(v["rop"]), 1) for a, v in r.items()}
        print(name, mname, out["calibration"][name][mname], f"{time.time()-t0:.0f}s", flush=True)

# 2) the configurations of the parameter table
for label, k, p, M, self_est in CONFIGS:
    prm = lwe_params(k, p, tag=label)
    out["configs"][label] = dict(k=k, p=p, M=M, n=prm.n, hw=prm.Xs.hamming_weight, self_estimate=self_est,
                                 sigma=float(prm.Xs.stddev))
    for mname, cm in MODELS:
        t0 = time.time()
        r = run_all(prm, cm)
        best = min(r, key=lambda a: r[a]["rop"])
        out["configs"][label][mname] = dict(attacks=r, min=round(r[best]["rop"], 1), best=best)
        print(f"{label:34s} {mname:26s} min=2^{r[best]['rop']:.1f} ({best})  "
              + "  ".join(f"{a}={v['rop']:.1f}" for a, v in r.items()), f"[{time.time()-t0:.0f}s]", flush=True)
    json.dump(out, open("h4_estimator_results.json", "w"), indent=1)

# 3) weak keys: the weight is Binomial(n, 2p/256), not fixed. The attacker picks a target weight w and
#    keeps trying keys; expected work to break ONE key = cost(w) / P(weight <= w). The pool (2^20 keys)
#    allows this as long as 1/P(weight<=w) <= 2^20.
label, k, p = CONFIGS[0][0], CONFIGS[0][1], CONFIGS[0][2]
n = 256 * k
mean = n * 2 * p / 256
sd = math.sqrt(n * (2 * p / 256) * (1 - 2 * p / 256))
for z in (0, 1, 2, 3, 4, 4.75):
    hw = int(mean - z * sd)
    prm = lwe_params(k, p, hw=hw, tag=f"w={hw}")
    cm = RC.ADPS16
    r = LWE.estimate(prm, red_cost_model=cm, deny_list=("arora-gb", "bkw", "bdd_mitm_hybrid"),
                     add_list=[("dual_mitm_hybrid", partial(dual_hybrid, mitm_optimization=True, red_cost_model=cm))],
                     jobs=4, quiet=True)
    c = min(log2(v["rop"]) for v in r.values())
    lp = log2(p_weight_le(n, p, hw))
    out["weak_keys"][hw] = dict(z=z, cost=round(c, 1), log2_P=round(lp, 1), effective=round(c - lp, 1),
                                within_pool=(-lp <= 20))
    print(f"weak-key w={hw} (mean-{z}sd): cost 2^{c:.1f}, P(w'<=w)=2^{lp:.1f}, effective 2^{c - lp:.1f}", flush=True)
    json.dump(out, open("h4_estimator_results.json", "w"), indent=1)

print("done")
