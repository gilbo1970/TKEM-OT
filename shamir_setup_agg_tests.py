"""Tests for the aggregate-only Shamir setup (T_j never published), masked scalar projections."""
import json, math, random, itertools, collections
import mlkem_threshold as M, tkem_ref as T, shamir_setup as S, shamir_setup_agg as G, h2h4
R = {}
def rec(name, ok, detail):
    R[name] = dict(ok=bool(ok), detail=str(detail)); print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail), flush=True)
def mk(t, size, label, p=24):
    return S.Cfg(1024, t, p, size, label), list(range(1, 2 * t)), S.new_signers(range(1, 60))
def lib_ok(res, i, Rr):
    cfg = res["cfg"]; Kl, c = cfg.L["lib_pub"].from_public_bytes(res["eks"][i]).encapsulate(); K, _ = S.decaps_shamir(res, i, c, Rr); return K == Kl

# 1. honest runs
cfg, ids, sks = mk(3, 3, b"a1"); res = G.setup_with_restarts(cfg, ids, sks)
oks = [lib_ok(res, i, list(r_)) for i in range(3) for r_ in itertools.combinations(res["ids"], 3)]
rec("honest_5of3_all_responder_sets_match_library", all(oks) and res["attempts"] == 1, f"{sum(oks)}/{len(oks)}")
for (t, p, lab) in [(5, 14, b"a2"), (7, 10, b"a3")]:
    cfg, ids, sks = mk(t, 1, lab, p); res = G.setup_with_restarts(cfg, ids, sks)
    rec(f"honest_{2*t-1}of{t}_matches_library", lib_ok(res, 0, random.sample(res["ids"], t)), "")

# 2. T_j never appears in the transcript, and the public key is A s + e of the SUMS
cfg, ids, sks = mk(3, 1, b"a4"); res = G.setup_with_restarts(cfg, ids, sks); T.set_level(1024)
Tj = [[M.add(a, b) for a, b in zip(M.matvec(cfg.A(0), res["dealt"][j]["secrets"][0][0]), res["dealt"][j]["secrets"][0][1])] for j in res["ids"]]
published = {tuple(p) for l in res["ids"] for p in res["tau"][l][0]} | {tuple(res["pub"][(j, 0)][l]) for j in res["ids"] for l in res["ids"]}
Tsum = [[sum(Tj[d][v][c] for d in range(5)) % M.Q for c in range(256)] for v in range(4)]
th = [M.dec(res["eks"][0][384 * v:384 * (v + 1)], 12) for v in range(4)]
rec("individual_T_j_not_published_only_their_sum", all(tuple(x) not in published for T_ in Tj for x in T_) and th == Tsum,
    "none of the 5 individual T_j (all 4 components) occurs among the published tau_l / projections; the public key equals sum_j T_j")

# 3. rogue-key: the corrupt dealer cannot cancel what it cannot see
cfg, ids, sks = mk(3, 2, b"a5"); res = G.setup_with_restarts(cfg, ids, sks)
adv = res["dealt"][1]["secrets"]; T.set_level(1024); broke = []
for i in range(2):
    Kl, c = cfg.L["lib_pub"].from_public_bytes(res["eks"][i]).encapsulate(); dk = b"".join(M.enc(x, 12) for x in adv[i][0])
    m_ = M.kpke_decrypt(dk, c); Kp, _ = M.G(m_ + M.H(res["eks"][i])); broke.append(Kp == Kl)
rec("corrupt_dealer_secret_alone_cannot_decrypt", not any(broke), "a corrupt dealer's own s_j (it never sees honest T_h, nothing to cancel) does not decrypt the aggregate key")

# 4. single-party misbehaviour -> correct blame
def one(beh, label):
    cfg, ids, sks = mk(3, 2, label)
    try: G.setup_attempt(cfg, ids, sks, beh); return None, "accepted"
    except S.SetupAbort as e: return e.blamed, str(e)
for name, beh, exp in [("dealer_sends_other_share_than_committed", {1: {"bad_share_to": 4}}, {1}),
                       ("dealer_committed_offpolynomial_sigma", {1: {"offpoly_to": 4}}, {1}),
                       ("dealer_committed_offpolynomial_epsilon", {1: {"offpoly_eps_to": 4}}, {1}),
                       ("dealer_hides_inconsistency_in_mask", {1: {"offpoly_mask_to": 4}}, {1}),
                       ("receiver_lies_in_projection", {2: {"lie_Y": 3}}, {2}),
                       ("receiver_false_complaint", {2: {"false_complaint": 3}}, {2}),
                       ("party_publishes_wrong_tau", {4: {"lie_tau": True}}, {4}),
                       ("party_withholds_round0", {1: {"withhold_r0": True}}, {1})]:
    bl, d = one(beh, name.encode()); rec(name, bl == exp, f"blamed={sorted(bl) if bl else bl} expected={sorted(exp)} ({d[:90]})")

# 5. large e: availability only; sampling + opening blames
cfg, ids, sks = mk(3, 3, b"a6"); res = G.setup_with_restarts(cfg, ids, sks, {2: {"large_e": True}})
fail = [not lib_ok(res, i, res["ids"][:3]) for i in range(3)]; bl = G.open_key_and_blame(res, 0)
rec("large_e_dealer_breaks_availability_and_is_blamed_by_opening", all(fail) and bl == {2}, f"decryption fails {sum(fail)}/3; blamed after opening key 0: {sorted(bl)}")

# 6. property test
random.seed(5); menu = ["bad_share_to", "offpoly_to", "offpoly_eps_to", "offpoly_mask_to", "lie_Y", "false_complaint", "lie_tau", "withhold_r0"]; fails = 0; att = []
for trial in range(16):
    cfg, ids, sks = mk(3, 1, b"p%d" % trial); corrupt = random.sample(ids, 2); beh = {}
    for c_ in corrupt:
        name = random.choice(menu); beh.setdefault(c_, {})[name] = True if name in ("lie_tau", "withhold_r0") else random.choice([x for x in ids if x != c_])
    res = G.setup_with_restarts(cfg, ids, sks, beh); att.append(res["attempts"])
    if not res["blamed_all"] <= set(corrupt) or not lib_ok(res, 0, res["ids"][:3]): fails += 1
rec("property_random_attacks_never_blame_honest", fails == 0, f"16 scenarios, 2 corrupt of 5; attempts {att}")

# 7. EXACT hiding (simulator) test on toy parameters: the coalition's view has the identical distribution for different honest secrets
def view_distribution(q, d, t, n, coalition, Brows, secret, masked, mask_mode="fresh"):
    R_ = len(Brows); cnt = collections.Counter()
    for a in itertools.product(range(q), repeat=d * (t - 1)):
        for mk_ in itertools.product(range(q), repeat=(R_ if mask_mode == "fresh" else 1) * t):
            def sig(x): return [(secret[c] + sum(a[c * (t - 1) + e] * x ** (e + 1) for e in range(t - 1))) % q for c in range(d)]
            def mu(x, r):
                rr = r if mask_mode == "fresh" else 0
                return (mk_[rr * t] + sum(mk_[rr * t + 1 + e] * x ** (e + 1) for e in range(t - 1))) % q
            view = []
            for x in coalition: view += sig(x) + [mu(x, r) for r in range(R_)]
            for x in range(1, n + 1):
                for r in range(R_):
                    view.append((sum(b * v for b, v in zip(Brows[r], sig(x))) + (mu(x, r) if masked else 0)) % q)
            cnt[tuple(view)] += 1
    return cnt
q, d = 5, 2; Br = [(1, 2), (3, 1)]; s1, s2 = (0, 0), (2, 3)
a_ = view_distribution(q, d, 2, 3, (1,), Br, s1, True) == view_distribution(q, d, 2, 3, (1,), Br, s2, True)
b_ = view_distribution(q, d, 2, 3, (1,), Br, s1, False) != view_distribution(q, d, 2, 3, (1,), Br, s2, False)
c_ = view_distribution(q, d, 2, 3, (1,), Br, s1, True, "reused") != view_distribution(q, d, 2, 3, (1,), Br, s2, True, "reused")
rec("toy_exhaustive_masked_view_identical_for_different_secrets_t2", a_, "q=5,d=2,t=2,n=3,R=2: all 5^6 randomnesses enumerated; the full view (coalition shares + every published y_{l,r}) has IDENTICAL distribution for s=(0,0) and s=(2,3)")
rec("toy_negative_controls_have_distinguishing_power", b_ and c_, "unmasked projections: distributions differ (leak); one mask scalar reused across rounds: distributions differ  => the test can detect leaks")
q, d = 3, 2; Br = [(1, 1), (1, 2)]
rec("toy_exhaustive_masked_view_identical_t3", view_distribution(q, d, 3, 5, (1, 2), Br, (0, 0), True) == view_distribution(q, d, 3, 5, (1, 2), Br, (1, 2), True),
    "q=3,d=2,t=3,n=5, coalition {1,2}: all 3^10 randomnesses enumerated; identical views")

# 8. soundness and effective security
bits = 16 * math.log2(M.Q); rec("projection_soundness_bits", bits > 180 and bits - 20 > 160, f"R=16 rounds, <=1/q each: {bits:.1f} bits per (dealer,key); after a union bound over 10^6 keys {bits-math.log2(1e6):.1f} bits (previous design: 128.4 / 108.4)")
rows = []
for (n, t, p) in [(5, 3, 24), (9, 5, 14), (13, 7, 10), (25, 13, 6)]:
    f, _ = h2h4.fail_log2(1024, h2h4.ternary(p / 256).power(n)); v = t * 2 * p / 256; s = h2h4.security(1024, 3329, v, (1 - 2 * p / 256) ** t)
    rows.append(dict(n=n, t=t, p=p, fail_log2=round(f, 1), aggregate_instance_bits=s["min"]))
rec("parameters_aggregate_only", all(r["aggregate_instance_bits"] >= 200 for r in rows[:3]), str(rows) + "  <- one instance only (sum of honest contributions): the weaker single-dealer instances are no longer public")
json.dump(R, open("shamir_setup_agg_results.json", "w"), indent=1, ensure_ascii=False)
print("TOTAL", sum(v["ok"] for v in R.values()), "/", len(R))
