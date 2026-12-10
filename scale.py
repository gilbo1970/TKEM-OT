import math, json
from math import comb
import h2h4 as H
Q=3329
def coal_sec(p256, k=4):
    n=256*k; v=2*p256/256; pz=1-2*p256/256
    s=H.security(n,Q,v,pz); return s
rows=[]
for n,t in [(3,2),(5,3),(7,4),(9,5),(11,6),(13,7)]:
    M=comb(n,t-1); held=comb(n-1,t-1)
    # largest p (1/256 units, step 0.25) with exact fail <= -128 at level 1024
    best=None
    p=0.25
    while p<=40:
        f,_=H.fail_log2(1024,H.ternary(p/256).power(M))
        if f<=-128: best=(p,f)
        else: break
        p+=0.25
    pm,fm=best if best else (None,None)
    sec=coal_sec(pm) if pm else None
    # security at fixed p=16 and its failure
    f16,_=H.fail_log2(1024,H.ternary(16/256).power(M)); s16=coal_sec(16)
    rows.append(dict(n=n,t=t,M=M,held_per_party=held,partial_bytes_to_combiner=M*384,seed_bytes_per_party=32*held,
        partials_per_responder=round(M/t,1),pmax_for_fail128=pm,fail_at_pmax=round(fm,1) if fm else None,
        coalition_bits_at_pmax=sec["min"] if sec else None, nonzeros_s_at_pmax=round(1024*2*pm/256) if pm else None,
        fail_at_p16=round(f16,1),coalition_bits_at_p16=s16["min"]))
    print(rows[-1],flush=True)
json.dump(rows,open('scale_results.json','w'),indent=1)
# sensitivity (5,3) at 1024
sens=[]
for p in (10,12,14,16,18,20,24,28):
    f,_=H.fail_log2(1024,H.ternary(p/256).power(10)); s=coal_sec(p)
    sens.append(dict(p=p,fail=round(f,1),sec=s["min"],primal=s["primal"],zero=s["zero_guess"])); print(sens[-1],flush=True)
json.dump(sens,open('sens_results.json','w'),indent=1)
