import json, math
from math import comb
import h2h4 as H
Q=3329
def sec(var, pz): return H.security(1024,Q,var,pz)
rows=[]
for n,t in [(5,3),(7,4),(9,5),(11,6),(13,7),(17,9),(25,13)]:
    # Shamir variant: s = sum of n ternary(p) -> total key dist = n-fold; coalition unknown = t honest contributions
    best=None; p=0.25
    while p<=30:
        f,_=H.fail_log2(1024,H.ternary(p/256).power(n))
        if f<=-128: best=(p,f)
        p+=0.25
        if best and f>-128: break
    if not best: rows.append(dict(n=n,t=t,note="no p")); continue
    p,f=best; v=t*2*p/256; pz=(1-2*p/256)**t
    s=sec(v,pz)
    rows.append(dict(n=n,t=t,p_per_party=p,fail_log2=round(f,1),coalition_var=round(v,3),coalition_bits=s["min"],
                     replicated_M=comb(n,t-1),shamir_share_bytes_per_key=1024*12//8,shamir_setup_bytes_per_key_per_dealer=(n-1)*1536))
    print(rows[-1],flush=True)
json.dump(rows,open('scale2_results.json','w'),indent=1)
