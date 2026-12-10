"""
Adversarial / weakness-hunting tests for TKEM-OT v1 (ML-KEM-1024, 3-of-5, ternary p=16/256).
Each test prints PASS/FAIL and the evidence; results go to adversarial_results.json.
v4 changes: entries that are statements rather than checks are recorded with kind="note" and are not
counted in TOTAL; the forward-secrecy test also checks that neither the root seed nor the leaf seed of the
burned index survives in the holder's state; dead code removed; output path no longer hard-coded.
"""
import os, json, math, time, statistics, itertools, random
from cryptography.hazmat.primitives.asymmetric import mldsa
import mlkem_threshold as M
import tkem_ref as T

R = {}
def rec(name, ok, detail):
    R[name] = dict(ok=bool(ok), detail=detail, kind="test"); print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail))
def note(name, detail):
    """A statement recorded next to the results. It checks nothing and is not counted as a test."""
    R[name] = dict(ok=None, detail=detail, kind="note"); print("NOTE " + name + " :: " + str(detail))

LEVEL, N, TT, P = 1024, 5, 3, 16
def fresh(size=6, label=b"t", level=LEVEL, **kw):
    ctx = T.Ctx(level, N, TT, P, size, label); seeds = T.dkg(ctx, **kw); return ctx, seeds
def leased(n):
    sk = mldsa.MLDSA65PrivateKey.generate(); return sk, {i: sk.public_key() for i in range(n)}

# ---------- T0/T1: byte-level sampling and domain separation
cnt = {1: 0, -1: 0, 0: 0}
for b in range(256): cnt[1 if b < P else (-1 if b < 2 * P else 0)] += 1
rec("chi_exact_probability", cnt[1] == P and cnt[-1] == P and cnt[0] == 256 - 2 * P, f"counts over the 256 byte values: {cnt} -> P(+-1)=p/256 exactly")
tags = T.ALL_TAGS
rec("domain_tags_distinct_prefix_free", len(set(tags)) == len(tags) and not any(a != b and b.startswith(a) for a in tags for b in tags), f"{len(tags)} tags")
ctx, seeds = fresh(2)
leaf = T.GGMKey(seeds[1][ctx.subsets[0]]).eval(0)
S0 = ctx.subsets[0]
rec("s_and_e_streams_differ", T.chi(leaf, ctx.pid, S0, b"s", 0, P) != T.chi(leaf, ctx.pid, S0, b"e", 0, P)
    and T.chi(leaf, ctx.pid, S0, b"s", 0, P) != T.chi(leaf, ctx.pid, S0, b"s", 1, P), "tag/j change the stream")

# ---------- T2: DKG equivocation
ctx = T.Ctx(LEVEL, N, TT, P, 2, b"dkg")
try:
    T.dkg(ctx, equivocate=(ctx.subsets[0], ctx.subsets[0][0], ctx.subsets[0][1])); rec("dkg_equivocation_detected", False, "not detected")
except T.Abort as e: rec("dkg_equivocation_detected", True, str(e))

ctx = T.Ctx(LEVEL, N, TT, P, 2, b"dkg2")
try: T.dkg(ctx, withhold=(ctx.subsets[0], ctx.subsets[0][2])); rec("dkg_withholding_detected", False, "")
except T.Abort as e: rec("dkg_withholding_detected", True, str(e) + "  [T2 above tests equivocation; this one tests non-reveal. Liveness attack: abort + blame + retry, not a confidentiality break]")

# ---------- T3: honest end-to-end, unmodified library sender, Merkle, authorisation
ctx, seeds = fresh(8, b"e2e"); pool, keys = T.build_pool(ctx, seeds)
sk, pks = leased(8); H = T.make_holders(ctx, keys, pks)
okK = 0; okM = 0; noise = []; tp = []
for i in range(8):
    Klib, c = T.lib_encaps(ctx, pool.eks[i])
    t0 = time.perf_counter(); K, st, w = T.threshold_decaps(pool, H, i, c, sk, [1, 2, 3]); tp.append(time.perf_counter() - t0)
    okK += (K == Klib)
    m = M.dec(M.enc(M.compress(w, 1), 1), 1)
    noise += [M.centered((wv - (M.Q + 1) // 2 * b) % M.Q) for wv, b in zip(w, m)]
    okM += T.mverify(i, pool.eks[i], len(pool.eks), T.mpath(pool.leaves, i), pool.root)
rec("interop_mlkem1024_lib_sender", okK == 8, f"{okK}/8 keys: threshold decapsulation == key produced by the cryptography library's MLKEM1024 encapsulate")
rec("merkle_inclusion_all", okM == 8, f"{okM}/8")
sd = statistics.pstdev(noise); k = ctx.k; Mn = len(ctx.subsets); Ve = Mn * 2 * P / 256
V_theory = k * 256 * Ve + k * 256 * Ve + 1 + k * 256 * Ve * (M.Q / 2 ** ctx.L["du"]) ** 2 / 12 + (M.Q / 2 ** ctx.L["dv"]) ** 2 / 12
rec("noise_matches_model", abs(sd / math.sqrt(V_theory) - 1) < 0.06, f"empirical sd={sd:.1f}, model sd={math.sqrt(V_theory):.1f}, max|noise|={max(abs(x) for x in noise)} (decryption limit q/4=832)")

# ---------- T4: rogue-key attack on pool construction
ctx, seeds = fresh(3, b"rogue"); corrupt = {1, 2}; Sx = (1, 2, 3)
atk = dict(corrupt=corrupt, S_star=Sx)
pool_n, _ = T.build_pool(ctx, seeds, attack=atk, agreement_check=False)
broken = 0
for i in range(3):
    Klib, c = T.lib_encaps(ctx, pool_n.eks[i])
    dk = b"".join(M.enc(x, 12) for x in atk["s_adv"][i])
    m = M.kpke_decrypt(dk, c); Kp, rp = M.G(m + M.H(pool_n.eks[i]))     # adversary alone, no honest party involved
    broken += (Kp == Klib)
rec("rogue_key_attack_works_WITHOUT_agreement_check", broken == 3, f"{broken}/3 keys fully decrypted by the 2 corrupt parties alone (they know the whole secret)")
atk2 = dict(corrupt=corrupt, S_star=Sx)
try: T.build_pool(ctx, seeds, attack=atk2, agreement_check=True); rec("rogue_key_attack_blocked_WITH_agreement_check", False, "pool accepted")
except T.Abort as e:
    rec("rogue_key_attack_blocked_WITH_agreement_check", True, str(e))
    rec("identifiable_abort_blames_exactly_the_cheaters", e.blamed == {1, 2}, f"blamed={sorted(e.blamed)}; honest party 3 not blamed")
    ctx_r = T.Ctx(LEVEL, N, TT, P, 3, b"rogue-retry"); seeds_r = T.dkg(ctx_r)          # replace the blamed parties, fresh DKG
    pool_r, _ = T.build_pool(ctx_r, seeds_r, agreement_check=True)
    rec("setup_succeeds_after_excluding_blamed", len(pool_r.eks) == 3, "fresh seeds, honest run accepted")
# the check must not reject an honest run
ctx, seeds = fresh(2, b"ok"); T.build_pool(ctx, seeds, agreement_check=True); rec("agreement_check_accepts_honest_run", True, "no false abort")

# ---------- T5: t-1 coalition cannot decrypt
ctx, seeds = fresh(4, b"coal"); pool, keys = T.build_pool(ctx, seeds); bad = {1, 2}; fails = 0; wrong_bits = []
for i in range(4):
    Klib, c = T.lib_encaps(ctx, pool.eks[i]); u, v = M.parse_ct(c); w = v
    for S in ctx.subsets:
        hold = [j for j in S if j in bad]
        if hold:
            leaf = T.GGMKey(seeds[hold[0]][S]).eval(i); sh, _ = T.comps(ctx, S, leaf)
            w = M.sub(w, M.intt(M.dotv(sh, [M.ntt(x) for x in u])))
    m = M.enc(M.compress(w, 1), 1); Kp, _ = M.G(m + M.H(pool.eks[i])); fails += (Kp != Klib)
    # true message bits for comparison
    ref = T.threshold_decaps(pool, T.make_holders(ctx, keys, leased(4)[1], require_auth=False), i, c, None, [1, 2, 3])[2]
    mt = M.enc(M.compress(ref, 1), 1); wrong_bits.append(sum(bin(a ^ b).count("1") for a, b in zip(m, mt)))
only = [S for S in ctx.subsets if not (set(S) & bad)]
rec("coalition_t_minus_1_fails", fails == 4, f"coalition knows {len(ctx.subsets) - len(only)}/{len(ctx.subsets)} components; the missing one(s) {only}; wrong message bits per key: {wrong_bits} of 256")

# ---------- T6: decryption oracle leak when requests are NOT authenticated (the weakness that forces authentication)
ctx, seeds = fresh(2, b"leak"); pool, keys = T.build_pool(ctx, seeds); sk, pks = leased(2)
Hn = T.make_holders(ctx, keys, pks, require_auth=False)
L = ctx.L; kk = ctx.k
def craft(a):                                  # ciphertext with u_j = constant polynomial a_j, v = 0
    u = b"".join(M.enc(M.compress([x] + [0] * 255, L["du"]), L["du"]) for x in a)
    return u + M.enc(M.compress([0] * 256, L["dv"]), L["dv"])
random.seed(1)
while True:
    a = [random.randrange(1, M.Q) for _ in range(kk)]
    ct = craft(a); ud, _ = M.parse_ct(ct); ac = [x[0] for x in ud]
    table = {}
    for combo in itertools.product((-1, 0, 1), repeat=kk): table[sum(x * y for x, y in zip(ac, combo)) % M.Q] = combo
    if len(table) == 3 ** kk: break
Sh = [S for S in ctx.subsets if not (set(S) & {1, 2})][0]       # the subset no corrupt party holds
hon = next(j for j in Sh if j not in (1, 2))
d = Hn[hon].partial(Sh, 0, ct, b"")
sh_true, _ = T.comps(ctx, Sh, T.GGMKey(seeds[hon][Sh]).eval(0))
true_s = [M.intt(x) for x in sh_true]
rec_s = [[0] * 256 for _ in range(kk)]
for l in range(256):
    combo = table[d[l]]
    for j in range(kk): rec_s[j][l] = combo[j] % M.Q
leak = all(rec_s[j] == true_s[j] for j in range(kk))
rec("unauthenticated_request_leaks_secret_component", leak, f"ONE crafted ciphertext to the honest holder of subset {Sh} returned the whole secret component of key 0 (all {kk*256} ternary coefficients). With t-1 corrupt parties knowing the rest, key 0 is fully broken -> requests MUST be authenticated and bound to the key lease")
Ha = T.make_holders(ctx, keys, pks, require_auth=True)
try: Ha[hon].partial(Sh, 1, ct, b"\x00" * 3309); rec("authenticated_service_refuses_forged_request", False, "answered")
except T.Refused as e: rec("authenticated_service_refuses_forged_request", True, str(e))
try: Ha[hon].partial(Sh, 1, ct, T.request_sig(mldsa.MLDSA65PrivateKey.generate(), ctx, 1, ct)); rec("request_signed_by_wrong_key_refused", False, "answered")
except T.Refused as e: rec("request_signed_by_wrong_key_refused", True, str(e))

# ---------- T7: burn rule, puncturing, forward secrecy
ctx, seeds = fresh(4, b"burn"); pool, keys = T.build_pool(ctx, seeds); sk, pks = leased(4); H = T.make_holders(ctx, keys, pks)
Klib, c = T.lib_encaps(ctx, pool.eks[0])
K1, st1, _ = T.threshold_decaps(pool, H, 0, c, sk, [1, 2, 3])
K1b, st1b, _ = T.threshold_decaps(pool, H, 0, c, sk, [1, 2, 3])                  # retry, same ciphertext
rec("retry_same_ciphertext_ok", K1 == Klib and K1b == Klib, "cached partial answers, key already punctured")
Klib2, c2 = T.lib_encaps(ctx, pool.eks[0])
try: T.threshold_decaps(pool, H, 0, c2, sk, [1, 2, 3]); rec("second_ciphertext_refused", False, "answered")
except T.Refused as e: rec("second_ciphertext_refused", True, str(e))
recover = []                                                                     # attacker seizes party 1 AFTER decryption
for S, kobj in keys[1].items():
    try: kobj.eval(0); recover.append(True)
    except T.Punctured: recover.append(False)
rec("forward_secrecy_after_burn", not any(recover), f"party 1 compromised after use: cannot recompute seed of key 0 in any of its {len(recover)} subsets")
# the state itself must not hold the root seed or the burned leaf seed (eval() refusing is not enough)
stored = {bytes(s_) for kobj in keys[1].values() for _d, _p, s_ in kobj.nodes}
leaked = [S for S in keys[1] if seeds[1][S] in stored or T.GGMKey(seeds[1][S]).eval(0) in stored]
rec("forward_secrecy_state_has_no_root_or_burned_leaf", not leaked, f"{len(stored)} stored node seeds checked; subsets whose root/leaf-0 seed survived: {leaked}")
note("forward_secrecy_persistence_not_tested", "the spec requires the punctured tree to be written to disk BEFORE d_S is sent; this suite only checks the in-memory object")
ok_other = all(kobj.eval(1) is not None for kobj in keys[1].values())
rec("other_keys_unaffected", ok_other, f"party-1 state: {sum(kobj.state_bytes() for kobj in keys[1].values())} bytes for {len(keys[1])} subsets, key 1 still derivable")
# GGM correctness: punctured evaluations agree with unpunctured
g = T.GGMKey(os.urandom(32)); ref = {i: g.eval(i) for i in (0, 1, 5, 77, 1023, (1 << 20) - 1)}
for pidx in (5, 77): g.puncture(pidx)
rec("ggm_puncture_consistent", all(g.eval(i) == ref[i] for i in (0, 1, 1023, (1 << 20) - 1)), "unpunctured indices evaluate identically after puncturing 5 and 77")
pun_ok = True
for pidx in (5, 77):
    try: g.eval(pidx); pun_ok = False
    except T.Punctured: pass
rec("ggm_punctured_points_unreachable", pun_ok, f"state after 2 punctures: {g.state_bytes()} bytes (depth {T.DEPTH})")

# ---------- Mode B: burn-receipt quorum vs rollback of a holder + a lessee that signs two ciphertexts
import copy
ctx, seeds = fresh(2, b"modeB"); poolB, keysB = T.build_pool(ctx, seeds); skB, pksB = leased(2)
Sh = [S for S in ctx.subsets if not (set(S) & {1, 2})][0]; hon = Sh[0]
def recover(d):
    out = [[0] * 256 for _ in range(kk)]
    for l in range(256):
        combo = table[d[l]]
        for j in range(kk): out[j][l] = combo[j] % M.Q
    return out
truth = [M.intt(x) for x in T.comps(ctx, Sh, T.GGMKey(seeds[hon][Sh]).eval(0))[0]]
results = {}
for mode in ("A", "B"):
    kk_ = {l: {S: copy.deepcopy(g) for S, g in keysB[l].items()} for l in keysB}
    Hm = T.make_holders(ctx, kk_, pksB, mode=mode)
    snap = Hm[hon].snapshot()                                           # state before the legitimate decryption
    Klib, c = T.lib_encaps(ctx, poolB.eks[0])
    K, st, _ = T.threshold_decaps(poolB, Hm, 0, c, skB, [1, 2, 3], receipts_from=[1, 2, 3, 4] if mode == "B" else None)
    assert K == Klib
    Hm[hon].restore(snap)                                               # ROLLBACK of one holder (backup restore / VM snapshot)
    try:
        sig2 = T.request_sig(skB, ctx, 0, ct)                           # lessee (bug/compromise) signs a second, crafted ciphertext
        if mode == "A": d = Hm[hon].partial(Sh, 0, ct, sig2)
        else:
            rc = []
            for j in [1, 2, 3, 4, 5]:
                try: rc.append(Hm[j].receipt(0, ct, sig2))
                except T.Refused: pass
            d = Hm[hon].partial(Sh, 0, ct, sig2, rc)
        results[mode] = "LEAK" if recover(d) == truth else "answered but no leak"
    except T.Refused as e: results[mode] = "refused: " + str(e)
rec("modeA_rollback_double_sign_leaks", results["A"] == "LEAK", results["A"])
rec("modeB_quorum_stops_rollback_double_sign", results["B"].startswith("refused"), results["B"] + "  (model bound: corrupt + rolled-back parties <= t-1)")

# ---------- per-key matrices, atomic partial
ctx, seeds = fresh(3, b"rho"); pool, keys = T.build_pool(ctx, seeds)
rec("per_key_rho_distinct", len({ek[-32:] for ek in pool.eks}) == 3, "every key has its own A_i (no shared matrix across the pool: no multi-target amortisation of A-dependent precomputation)")

# ---------- T8/T9: tampered ciphertext, lying holder
ctx, seeds = fresh(4, b"lie"); pool, keys = T.build_pool(ctx, seeds); sk, pks = leased(4); H = T.make_holders(ctx, keys, pks)
Klib, c = T.lib_encaps(ctx, pool.eks[1]); bad = bytearray(c); bad[-1] ^= 0x10
K, st, _ = T.threshold_decaps(pool, H, 1, bytes(bad), sk, [1, 2, 3]); rec("tampered_ciphertext_rejected", K is None and st == "rejected", st)
Klib, c = T.lib_encaps(ctx, pool.eks[2])
K, st, _ = T.threshold_decaps(pool, H, 2, c, sk, [1, 2, 3], liar=1); rec("lying_holder_detected", K is None and st == "rejected", f"status={st} (the FO check catches a wrong partial without identifying who)")
K2, st2, _ = T.threshold_decaps(pool, H, 2, c, sk, [2, 3, 4]); rec("retry_without_liar_succeeds", K2 == Klib, f"status={st2}")
note("note_rejected_attempt_binds_key", "a tampered ciphertext used up key 1 (holders bound it): DoS only for the leaseholder; lease gating limits who can do this")

# ---------- T10: Merkle weaknesses
ctx, seeds = fresh(5, b"mk"); pool, keys = T.build_pool(ctx, seeds)
cnt5 = len(pool.eks); p4 = T.mpath(pool.leaves, 4)
good = T.mverify(4, pool.eks[4], cnt5, p4, pool.root)
dup = T.mroot(pool.leaves + [pool.leaves[-1]])                                    # CVE-2012-2459 style duplicate-last-leaf tree
rec("merkle_odd_leaf_not_duplicable", good and dup != pool.root, "promote-instead-of-duplicate: tree with a duplicated last leaf has a different root")
rec("merkle_wrong_index_rejected", not T.mverify(3, pool.eks[4], cnt5, p4, pool.root), "path of key 4 does not verify as key 3")
rec("merkle_wrong_count_rejected", not T.mverify(4, pool.eks[4], 6, p4, pool.root) and not T.mverify(4, pool.eks[4], cnt5, p4 + [b"x" * 32], pool.root), "count/path length bound")
swapped = bytearray(pool.eks[0]); swapped[0] ^= 1
rec("merkle_modified_key_rejected", not T.mverify(0, bytes(swapped), cnt5, T.mpath(pool.leaves, 0), pool.root), "")

# ---------- T11: signed header (ML-DSA-65)
sk_pool = mldsa.MLDSA65PrivateKey.generate(); hdr = pool.header(); sig = sk_pool.sign(hdr)
sk_pool.public_key().verify(sig, hdr)
try: sk_pool.public_key().verify(sig, hdr[:-1] + bytes([hdr[-1] ^ 1])); okh = False
except Exception: okh = True
rec("pool_header_signature", okh, f"ML-DSA-65 signature over (pool id, level, n, t, p, count, rho, Merkle root): {len(sig)} bytes")

# ---------- T12: failure rate over many keys (sanity; true rate ~2^-138 is not measurable)
ctx, seeds = fresh(40, b"many"); pool, keys = T.build_pool(ctx, seeds); sk, pks = leased(40); H = T.make_holders(ctx, keys, pks)
okc = 0; noise40 = []
for i in range(40):
    Klib, c = T.lib_encaps(ctx, pool.eks[i]); K, st, w = T.threshold_decaps(pool, H, i, c, sk, [2, 4, 5]); okc += (K == Klib)
    mb = M.dec(M.enc(M.compress(w, 1), 1), 1); noise40 += [M.centered((wv - (M.Q + 1) // 2 * b) % M.Q) for wv, b in zip(w, mb)]
import h2h4, numpy as np
Lh = h2h4.LEVELS[1024]; Mn_ = len(ctx.subsets); keyd = h2h4.ternary(P / 256).power(Mn_); nn_ = 256 * Lh["k"]
r_, e1_, e2_ = h2h4.cbd(2), h2h4.cbd(2), h2h4.cbd(2)
Nd = h2h4.product(keyd, r_).power(nn_).conv(h2h4.product(keyd, e1_.conv(h2h4.comp_err(Lh["du"]))).power(nn_)).conv(e2_).conv(h2h4.comp_err(Lh["dv"]))
sdN = math.sqrt(Nd.var()); pf = Nd.tail(M.Q // 4)
emp = np.array(noise40); tails = []
for kσ in (1, 2, 3):
    tails.append((kσ, float((np.abs(emp) > kσ * sdN).mean()), Nd.tail(kσ * sdN)))
ok_tail = all(abs(e - m) < 4 * math.sqrt(m * (1 - m) / len(emp)) + 1e-9 for _, e, m in tails)
rec("noise_distribution_matches_exact_convolution", ok_tail, "P(|noise|>k*sigma) empirical vs exact: " + "; ".join(f"{k}s: {e:.4f} vs {m:.4f}" for k, e, m in tails) + f" over {len(emp)} samples. The 2^-138 figure comes from the exact tail of the convolution, which cannot be sampled; this test only validates the bulk and the first three sigma.")
note("exact_failure_probability_this_config", f"log2(256*P(|N|>q/4)) = {math.log2(256 * pf):.1f} from the exact discrete convolution (not from sigma); model sd={sdN:.1f}")
rec("40_keys_different_responders", okc == 40, f"{okc}/40 correct with responders {{2,4,5}}")

json.dump(R, open(os.environ.get("ADV_OUT", "adversarial_results.json"), "w"), indent=1, ensure_ascii=False)
tests = [v for v in R.values() if v["kind"] == "test"]
print("\nTOTAL", sum(v["ok"] for v in tests), "/", len(tests), "tests passed;", len(R) - len(tests), "notes (not counted)")
