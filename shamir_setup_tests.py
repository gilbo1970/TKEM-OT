"""Attack tests for the Shamir setup (shamir_setup.py).  Level ML-KEM-1024, n=2t-1."""
import os, json, math, random, itertools, time
import mlkem_threshold as M, tkem_ref as T, shamir_setup as S
R = {}
def rec(name, ok, detail):
    R[name] = dict(ok=bool(ok), detail=str(detail)); print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail), flush=True)
P_COEF = 24
def lib_roundtrip(res, i, R_):
    cfg = res["cfg"]; Kl, c = cfg.L["lib_pub"].from_public_bytes(res["eks"][i]).encapsulate(); K, w = S.decaps_shamir(res, i, c, R_); return K == Kl, w
def mk(t, size, label, p=P_COEF):
    cfg = S.Cfg(1024, t, p, size, label); ids = list(range(1, 2 * t)); sks = S.new_signers(range(1, 60)); return cfg, ids, sks

# 1. honest runs: all responder sets
cfg, ids, sks = mk(3, 3, b"h1"); res = S.setup_with_restarts(cfg, ids, sks)
oks = [lib_roundtrip(res, 0, list(Rr))[0] for Rr in itertools.combinations(res["ids"], 3)]
rec("honest_5of3_all_10_responder_sets_match_library", all(oks) and res["attempts"] == 1, f"{sum(oks)}/10 responder sets give the key produced by the unmodified MLKEM1024 sender; {res['attempts']} attempt")
cfg, ids, sks = mk(5, 2, b"h2", p=14); t0 = time.time(); res9 = S.setup_with_restarts(cfg, ids, sks)
ok9 = all(lib_roundtrip(res9, i, random.sample(res9["ids"], 5))[0] for i in range(2))
rec("honest_9of5_matches_library", ok9, f"setup {time.time()-t0:.1f}s in pure Python, per-party share per key = {1024*12//8} bytes")
cfg, ids, sks = mk(7, 1, b"h3", p=10); res13 = S.setup_with_restarts(cfg, ids, sks)
rec("honest_13of7_matches_library", lib_roundtrip(res13, 0, random.sample(res13["ids"], 7))[0], "")

# 2. coalition of t-1 shares cannot decrypt
cfg, ids, sks = mk(3, 2, b"coal"); res = S.setup_with_restarts(cfg, ids, sks); bad = []
for i in range(2):
    Kl, c = cfg.L["lib_pub"].from_public_bytes(res["eks"][i]).encapsulate(); u, v = M.parse_ct(c); un = [M.ntt(x) for x in u]
    coal = res["ids"][:2]; lam = S.lagrange_at(res["ids"][:3], 0); w = v
    for L, l in zip(lam, res["ids"][:3]):
        if l in coal: w = M.sub(w, [x * L % M.Q for x in M.intt(M.dotv(res["shares"][l][i], un))])        # the 3rd (honest) term is missing
    m_ = M.enc(M.compress(w, 1), 1); Kp, _ = M.G(m_ + M.H(res["eks"][i])); bad.append(Kp != Kl)
rec("coalition_t_minus_1_cannot_decrypt", all(bad), "decryption with the t-1 corrupt shares only gives a wrong key")

# 3. ROGUE KEY: naive (no commit-reveal) vs commit-reveal
cfg, ids, sks = mk(3, 2, b"rogue"); beh = {1: {"cancel": True}}
res = S.setup_attempt(cfg, ids, sks, beh, commit_reveal=False)           # naive: no commit-reveal -> accepted!
broke = []
for i in range(2):
    Kl, c = cfg.L["lib_pub"].from_public_bytes(res["eks"][i]).encapsulate()
    dk = b"".join(M.enc(x, 12) for x in beh[1]["s_adv"][i]); m_ = M.kpke_decrypt(dk, c); Kp, _ = M.G(m_ + M.H(res["eks"][i])); broke.append(Kp == Kl)
honest_fail = [lib_roundtrip(res, i, [2, 3, 4])[0] for i in range(2)]
rec("NAIVE_setup_rogue_cancel_succeeds", all(broke) and not any(honest_fail), f"one corrupt dealer: all checks (polynomial, T-relation) PASS, pool accepted; the adversary alone decrypts {sum(broke)}/2 keys; the honest parties' decryption fails ({honest_fail}). The cancelling e* is large but nobody checks smallness in setup")
log = []
try: S.setup_attempt(cfg, ids, sks, {1: {"cancel": True}}, commit_reveal=True); rec("commit_reveal_blocks_rogue_cancel", False, "accepted")
except S.SetupAbort as e: rec("commit_reveal_blocks_rogue_cancel", e.blamed == {1}, str(e))
res = S.setup_with_restarts(cfg, ids, sks, {1: {"cancel": True}}, log=log)
rec("restart_after_rogue_gives_honest_pool", lib_roundtrip(res, 0, res["ids"][:3])[0] and 1 not in res["ids"], f"{res['attempts']} attempts; party 1 replaced; log={log}")

# 4. targeted single-dealer cheats: who is blamed
def one(beh, label):
    cfg, ids, sks = mk(3, 2, label); log = []
    try: S.setup_attempt(cfg, ids, sks, beh); return None, "accepted"
    except S.SetupAbort as e: return e.blamed, str(e)
for name, beh, exp in [
    ("dealer_sends_other_share_than_committed", {1: {"bad_share_to": 4}}, {1}),
    ("dealer_commits_offpolynomial_share", {1: {"offpoly_to": 4}}, {1}),
    ("dealer_tries_to_hide_inconsistency_with_mask", {1: {"offpoly_mask_to": 4}}, {1}),
    ("receiver_lies_in_projection_honest_dealer", {2: {"lie_Y": 3}}, {2}),
    ("receiver_false_complaint", {2: {"false_complaint": 3}}, {2}),
    ("dealer_withholds_reveal", {1: {"withhold_reveal": True}}, {1}),
    ("party_withholds_round0", {1: {"withhold_r0": True}}, {1})]:
    bl, d = one(beh, name.encode()); rec(name, bl == exp, f"blamed={sorted(bl) if bl else bl} expected={sorted(exp)}  ({d[:110]})")

# 5. large e: passes setup, DoS, caught by sampling + opening
cfg, ids, sks = mk(3, 3, b"largee"); res = S.setup_with_restarts(cfg, ids, sks, {2: {"large_e": True}})
fail = [not lib_roundtrip(res, i, res["ids"][:3])[0] for i in range(3)]
bl = S.open_key_and_blame(res, 0)
rec("large_e_dealer_passes_setup_but_breaks_every_key", all(fail) and res["attempts"] == 1, f"setup accepted at attempt {res['attempts']}; decryption fails on {sum(fail)}/3 keys -> availability attack only")
rec("sample_test_then_open_blames_large_e_dealer", bl == {2}, f"blamed after opening key 0: {sorted(bl)}")

# 6. property test: random behaviours of t-1 corrupt parties -> never an honest party blamed, final pool honest
random.seed(11); fails = 0; total = 0; blamed_union = set(); attempts = []
menu = [("bad_share_to", lambda c, h: random.choice(h)), ("offpoly_to", lambda c, h: random.choice(h)), ("lie_Y", lambda c, h: random.choice(h)),
        ("false_complaint", lambda c, h: random.choice(h)), ("withhold_reveal", lambda c, h: True), ("cancel", lambda c, h: True), ("withhold_r0", lambda c, h: True), ("offpoly_mask_to", lambda c, h: random.choice(h))]
for trial in range(14):
    cfg, ids, sks = mk(3, 1, b"prop%d" % trial); corrupt = random.sample(ids, 2); beh = {}
    for c_ in corrupt:
        name, arg = random.choice(menu); beh.setdefault(c_, {})[name] = arg(c_, [x for x in ids if x != c_])
    res = S.setup_with_restarts(cfg, ids, sks, beh); total += 1; blamed_union |= res["blamed_all"]; attempts.append(res["attempts"])
    if not res["blamed_all"] <= set(corrupt) or not lib_roundtrip(res, 0, res["ids"][:3])[0]: fails += 1
rec("property_random_attacks_never_blame_honest_and_end_honest", fails == 0, f"{total} random scenarios with t-1=2 corrupt parties, attempts per scenario {attempts}, blamed ever: {sorted(blamed_union)}")

# 6b. information leaked by the published projections: v1 (unmasked, B*sigma_l) vs v2 (masked)
import math
T.set_level(1024); ids5 = [1, 2, 3, 4, 5]; kk = 4
sec = [M.ntt(S.small_poly(24)) for _ in range(kk)]; sh = S.share_polys(sec, 3, ids5)
mk_ = S.share_polys([[random.randrange(M.Q) for _ in range(256)] for _ in range(kk)], 3, ids5)
Brows = [S.proj_rows(b"leak" + bytes([r]), 1, kk * 256)[0] for r in range(12)]; cs = [random.randrange(1, M.Q) for _ in range(12)]
lam = S.lagrange_at(ids5[:3], 0); truth = [sum(a * b for a, b in zip(B_, S.flat(sec))) % M.Q for B_ in Brows]
old = [[sum(a * b for a, b in zip(B_, S.flat(sh[l]))) % M.Q for B_ in Brows] for l in ids5]
oldrec = [sum(L * old[ix][r] for L, ix in zip(lam, range(3))) % M.Q for r in range(12)]
new = {l: S.ymask(Brows, cs, sh[l], mk_[l]) for l in ids5}
newrec = [sum(L * new[l][r] for L, l in zip(lam, ids5[:3])) % M.Q for r in range(12)]
rec("projections_v1_leaked_B_times_s_and_v2_does_not", oldrec == truth and sum(a == b for a, b in zip(newrec, truth)) == 0,
    f"unmasked: interpolation returned all 12 linear forms of the secret exactly; masked: 0/12 equal to <B_r,s> (each one is hidden by a fresh uniform <B_r,mu>)")
per_round = math.log2(M.Q / 2); rec("projection_soundness_bits", 12 * per_round >= 128 and 8 * math.log2(M.Q) < 100,
    f"old m=8: {8*math.log2(M.Q):.1f} bits (expert was right); new: 12 rounds of (<=2/q) = {12*per_round:.1f} bits (c exceptional or B_r in kernel); Z-check 12 rows = {12*math.log2(M.Q):.1f} bits")

# 7. parameters / noise for the Shamir variant (exact convolution, self estimator)
import h2h4
rows = []
for (n, t, p) in [(5, 3, 24), (9, 5, 14), (13, 7, 10)]:
    f, sd = h2h4.fail_log2(1024, h2h4.ternary(p / 256).power(n)); v = t * 2 * p / 256; pz = (1 - 2 * p / 256) ** t
    s = h2h4.security(1024, 3329, v, pz); s1 = h2h4.security(1024, 3329, 2 * p / 256, 1 - 2 * p / 256)
    rows.append(dict(n=n, t=t, p=p, fail_log2=round(f, 1), sum_bits=s["min"], single_dealer_bits=s1["min"], effective_bits=round(min(s["min"], s1["min"] + math.log2(t)), 1)))
rec("parameters_shamir_variant_effective_security", all(r["fail_log2"] <= -128 for r in rows) and rows[0]["effective_bits"] >= 192 and rows[2]["effective_bits"] < 150,
    str(rows) + "  <- effective = min(sum instance, t independent single-dealer instances); n=13 falls to ~141 (own estimator)")
json.dump(R, open("shamir_setup_results.json", "w"), indent=1, ensure_ascii=False)
print("TOTAL", sum(v["ok"] for v in R.values()), "/", len(R))
