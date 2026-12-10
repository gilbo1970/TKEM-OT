"""
H4 supplementary runs (lattice-estimator):
 (a) the CBD eta=1 row of the parameter table (768, 3-of-5);
 (b) guessing zeros in the ERROR e* (not only the secret). A guess e_j = 0 turns sample j into an exact
     equation; eliminating one secret coordinate with it leaves LWE(n-g, m-g) with the same distributions.
     P(g guessed coordinates all zero) = (1-2p/256)^g. Expected cost = cost(n-g, m-g) / P.
     The estimator's hybrids only guess secret coordinates, so this is a check the estimator does not do.
Usage: PYTHONPATH=<lattice-estimator> python h4_extra.py
"""
import json, math
from functools import partial
from estimator import LWE, ND, RC
from estimator.lwe_dual import dual_hybrid
from sage.all import RR, oo

Q = 3329
def lg(x): return float(RR(x).log(2)) if x != oo else float("inf")
out = {}

# (a) CBD eta=1, 768, 3-of-5
P = LWE.Parameters(n=768, q=Q, Xs=ND.CenteredBinomial(1), Xe=ND.CenteredBinomial(1), m=768, tag="768 3-of-5 CBD1")
for name, cm in (("core-SVP", RC.ADPS16), ("MATZOV", RC.MATZOV)):
    r = LWE.estimate(P, red_cost_model=cm, deny_list=("arora-gb", "bkw"), jobs=4, quiet=True)
    best = min(r, key=lambda a: lg(r[a]["rop"]))
    out[f"cbd1_768_{name}"] = {a: round(lg(v["rop"]), 1) for a, v in r.items()}
    print("768 3-of-5 CBD eta=1", name, f"min=2^{lg(r[best]['rop']):.1f} ({best})", out[f"cbd1_768_{name}"], flush=True)

# (b) error-zero guessing on the recommended configuration (1024, p=16/256)
n, p = 1024, 16
dens = 2 * p / 256
out["error_zero_guess"] = {}
for g in (0, 32, 64, 96, 128, 192, 256):
    nn = n - g
    hw = round(nn * dens)
    Xs = ND.SparseTernary(hw // 2, hw - hw // 2, nn)
    Xe = ND.SparseTernary(round(nn * p / 256), round(nn * p / 256), nn)
    Pg = LWE.Parameters(n=nn, q=Q, Xs=Xs, Xe=Xe, m=nn, tag=f"g={g}")
    cm = RC.ADPS16
    r = LWE.estimate(Pg, red_cost_model=cm, deny_list=("arora-gb", "bkw", "bdd_mitm_hybrid", "dual"), jobs=4, quiet=True)
    c = min(lg(v["rop"]) for v in r.values())
    lp = g * math.log2(1 - dens)
    out["error_zero_guess"][g] = dict(cost=round(c, 1), log2_P=round(lp, 1), effective=round(c - lp, 1))
    print(f"e-zero guess g={g}: LWE({nn},{nn}) cost 2^{c:.1f}, P=2^{lp:.1f}, effective 2^{c - lp:.1f}", flush=True)
    json.dump(out, open("h4_extra_results.json", "w"), indent=1)
print("done")
