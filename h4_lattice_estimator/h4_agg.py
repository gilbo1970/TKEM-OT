"""H4 for the aggregate-only Shamir setup: the coalition faces s = sum of t honest ternary(p/256) contributions
(it knows the t-1 corrupt ones).  Modelled in lattice-estimator as a discrete Gaussian with the same variance,
after printing the exact distribution of the sum (P(0) shows how far it is from sparse)."""
import math, json
from itertools import product
from estimator import LWE, ND, RC
from sage.all import RR, oo
lg = lambda x: float(RR(x).log(2)) if x != oo else float("inf")
out = []
for n, t, p in [(5, 3, 24), (9, 5, 14), (13, 7, 10), (25, 13, 6)]:
    q = p / 256
    dist = {0: 1.0}
    for _ in range(t):
        nd = {}
        for v, pr in dist.items():
            for d, pd in ((-1, q), (0, 1 - 2 * q), (1, q)): nd[v + d] = nd.get(v + d, 0) + pr * pd
        dist = nd
    var = t * 2 * q
    P = LWE.Parameters(n=1024, q=3329, Xs=ND.DiscreteGaussian(math.sqrt(var)), Xe=ND.DiscreteGaussian(math.sqrt(var)), m=1024)
    row = dict(n=n, t=t, p=p, var=round(var, 3), P0=round(dist[0], 3))
    for name, cm in (("coreSVP", RC.ADPS16), ("MATZOV", RC.MATZOV)):
        r = LWE.estimate(P, red_cost_model=cm, deny_list=("arora-gb", "bkw", "bdd_mitm_hybrid"), jobs=4, quiet=True)
        b = min(r, key=lambda a: lg(r[a]["rop"])); row[name] = round(lg(r[b]["rop"]), 1); row[name + "_attack"] = b
    out.append(row); print(row, flush=True)
json.dump(out, open("h4_agg_results.json", "w"), indent=1)
