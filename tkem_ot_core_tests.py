"""Tests for TKEM-OT Core (ideal dealer + standard ML-KEM key)."""
import json, math, random, itertools, collections
import mlkem_threshold as M, tkem_ref as T, shamir_setup as S, tkem_ot_core as C
R = {}
def rec(name, ok, detail):
    R[name] = dict(ok=bool(ok), detail=str(detail)); print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail), flush=True)

# 1. key = genuine ML-KEM-1024 key
ok = True
for _ in range(3):
    key = C.core_keygen(1024, 3, 5); ok &= key["lib"].public_key().public_bytes_raw() == key["ek"]
rec("core_key_is_the_fips203_keygen_output", ok, "ek from my FIPS 203 KeyGen equals the one the cryptography library derives from the same seed (3 seeds)")

# 2. threshold decapsulation == library decapsulation, any n (no noise budget at all)
rows = []
for (n, t) in [(3, 2), (5, 3), (9, 5), (13, 7), (25, 13)]:
    key = C.core_keygen(1024, t, n); good = 0; trials = 0
    for _ in range(3):
        Kl, c = key["lib"].public_key().encapsulate()          # sender: unmodified library
        for _ in range(2):
            Rr = sorted(random.sample(key["ids"], t)); trials += 1; K = C.decaps(key, c, Rr); good += (K == Kl == key["lib"].decapsulate(c))
    rows.append((n, t, f"{good}/{trials}"))
rec("core_matches_library_for_n_up_to_25", all(a.split('/')[0] == a.split('/')[1] for _, _, a in rows), rows)

# 3. t-1 shares + wrong key
key = C.core_keygen(1024, 3, 5); Kl, c = key["lib"].public_key().encapsulate(); u, v = M.parse_ct(c)
part = {l: C.partial(key, l, c) for l in (1, 2)}; lam = S.lagrange_at([1, 2, 3], 0); w = v
for L_, l in zip(lam[:2], (1, 2)): w = M.sub(w, [x * L_ % M.Q for x in part[l]])
m_ = M.enc(M.compress(w, 1), 1); Kp, _ = M.G(m_ + M.H(key["ek"]))
rec("core_t_minus_1_shares_do_not_decrypt", Kp != Kl, "decryption with only t-1 contributions yields a wrong key")

# 4. exhaustive perfect secrecy of t-1 Shamir shares (toy field) => G1 reduces EXACTLY to ML-KEM IND-CCA
def views(secret, q, t, coalition):
    cnt = collections.Counter()
    for coef in itertools.product(range(q), repeat=t - 1):
        cnt[tuple(((secret + sum(c * x ** (e + 1) for e, c in enumerate(coef))) % q) for x in coalition)] += 1
    return cnt
ok = all(views(a, 7, 3, (1, 2)) == views(b, 7, 3, (1, 2)) for a in range(7) for b in range(7))
ok &= all(views(a, 5, 4, (1, 2, 3)) == views(b, 5, 4, (1, 2, 3)) for a in range(5) for b in range(5))
rec("coalition_view_independent_of_secret_exhaustive", ok, "(q=7,t=3) and (q=5,t=4): the t-1 shares have the identical distribution for every secret => the coalition's share view can be simulated from nothing; with no decryption queries the game equals ML-KEM's own IND-CCA2 game")

# 5. THE ONE-QUERY LEAK: an authorised partial decryption of an ADVERSARIAL ciphertext reveals s_0 exactly
T.set_level(1024); key = C.core_keygen(1024, 3, 5)
u0 = [random.randrange(M.Q) for _ in range(256)]                        # u = (u0, 0, 0, 0), v = 0
cs = b"".join(M.enc(M.compress(x, 11), 11) for x in [u0] + [[0] * 256] * 3) + M.enc(M.compress([0] * 256, 5), 5)
uu, vv = M.parse_ct(cs); partials = {l: C.partial(key, l, cs) for l in (1, 2, 4)}; w = C.combine(key, cs, (1, 2, 4), partials)
diff = M.sub(vv, w)                                                     # = u0 * s_0  in R_q
U0 = M.ntt(uu[0]); D = M.ntt(diff); s0 = [0] * 256              # ML-KEM NTT product acts on coefficient PAIRS: solve a 2x2 system per pair
for p in range(128):
    cols = []
    for off in (0, 1):
        E = [0] * 256; E[2 * p + off] = 1; cols.append(M.mul_ntt(U0, E)[2 * p:2 * p + 2])
    a, b, c_, d_ = cols[0][0], cols[1][0], cols[0][1], cols[1][1]; det = (a * d_ - b * c_) % M.Q; di = pow(det, -1, M.Q)
    y0, y1 = D[2 * p], D[2 * p + 1]
    s0[2 * p] = (d_ * y0 - b * y1) * di % M.Q; s0[2 * p + 1] = (-c_ * y0 + a * y1) * di % M.Q
rec("ONE_QUERY_LEAK_adversarial_ciphertext_reveals_s0", s0 == key["s_hat"][0], "one partial-decryption round on c*=(u0,0,0,0,v=0) lets the combiner solve s_0 EXACTLY (256 NTT coefficients, 1/4 of the key). So a key must only ever be opened for the legitimate ciphertext (authentication + binding of H(c)) and is burned afterwards; residual secrecy of the burned key = MLWE with 3 of 4 secret components")
json.dump(R, open("tkem_ot_core_results.json", "w"), indent=1)
print("TOTAL", sum(v["ok"] for v in R.values()), "/", len(R))
