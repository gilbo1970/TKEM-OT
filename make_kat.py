"""Known-answer test for TKEM-OT v1 (ML-KEM-1024, n=5, t=3, p=16/256, 4 keys). Fully deterministic.

Writes two files:
  kat_tkem_ot_v1.json       - the v3 KAT (hashes only), unchanged byte for byte
  kat_tkem_ot_v1_full.json  - v4: the same run with every intermediate value in full, so an independent
                              implementation can reproduce it step by step (DKG -> seeds -> GGM leaves ->
                              components -> contributions -> ek -> ciphertext -> partials -> K).

Deterministic DKG used by the KAT (test mode only; real setups draw r_{S,j} from a CSPRNG):
  r_{S,j} = SHAKE256(det || encS(S) || u8(j), 32),  det = b"KAT-1-dkg"
"""
import json
import mlkem_threshold as M, tkem_ref as T

ctx = T.Ctx(1024, 5, 3, 16, 4, b"KAT-1"); DET = b"KAT-1-dkg"; seeds = T.dkg(ctx, det=DET)
pool, keys = T.build_pool(ctx, seeds)
hx = lambda b: b.hex()
enc_poly2 = lambda d: b"".join(x.to_bytes(2, "big") for x in d)          # partial-answer encoding used for partials_sha3

out = dict(params=dict(level=1024, n=5, t=3, p=16, size=4, label="KAT-1", dkg_det="KAT-1-dkg"),
           pool_id=hx(ctx.pid), rho=hx(ctx.rho),
           subset_seed_sha3={str(S): hx(T.sha3(seeds[S[0]][S])) for S in ctx.subsets},
           ek_sha3=[hx(T.sha3(e)) for e in pool.eks], ek0_first32=hx(pool.eks[0][:32]),
           merkle_root=hx(pool.root), header_sha3=hx(T.sha3(pool.header())), vectors=[])

full = dict(
    description="TKEM-OT v1 full KAT. Byte strings are hex. Polynomials are lists of 256 integers mod 3329 in the "
                "normal (not NTT) domain unless the key name says _ntt. Subset keys are str(tuple) of 1-based parties.",
    params=out["params"],
    dkg_rule="r_{S,j} = SHAKE256(det || encS(S) || u8(j), 32); commit = SHA3-256(DOM(dkg-commit) || pid || encS(S) || u8(j) || r); "
             "k_S = SHAKE256(DOM(dkg-seed) || pid || encS(S) || r_{S,j1} || ... (holders ascending), 32); "
             "rho = SHAKE256(DOM(rho) || pid || all commitments in sorted (S, j) order, 32); rho_i = SHAKE256(DOM(rho-key) || pid || rho || u64(i), 32)",
    pid_rule="pid = SHA3-256(DOM(pool-id) || u16(level) || u8(n) || u8(t) || u8(p) || u32(size) || label)",
    pool_id=hx(ctx.pid), rho=hx(ctx.rho),
    dkg=[], subset_seed={str(S): hx(seeds[S[0]][S]) for S in ctx.subsets},
    keys=[], header=hx(pool.header()), merkle_root=hx(pool.root), merkle_leaves=[hx(l) for l in pool.leaves],
    vectors=[])
for S in ctx.subsets:
    for j in S:
        r = T.shake(DET + T.encS(S) + bytes([j]), 32)
        full["dkg"].append(dict(S=str(S), j=j, r=hx(r), commit=hx(T.sha3(T.D_DKGC + ctx.pid + T.encS(S) + bytes([j]) + r))))

for i in range(4):
    k = dict(i=i, rho_i=hx(ctx.rho_i(i)), ek=hx(pool.eks[i]), merkle_path=[hx(x) for x in T.mpath(pool.leaves, i)], subsets={})
    for S in ctx.subsets:
        leaf = T.GGMKey(seeds[S[0]][S]).eval(i)
        k["subsets"][str(S)] = dict(ggm_leaf=hx(leaf),
                                    s=[[x if x < 2 else x - M.Q for x in T.chi(leaf, ctx.pid, S, b"s", j, ctx.p)] for j in range(ctx.k)],
                                    e=[[x if x < 2 else x - M.Q for x in T.chi(leaf, ctx.pid, S, b"e", j, ctx.p)] for j in range(ctx.k)],
                                    contribution_ntt=hx(T.enc_T([T.contribution(ctx, S, leaf, i)])))
    full["keys"].append(k)

for i in range(4):
    m = bytes([i + 1]) * 32
    Kk, c = M.encaps_internal(pool.eks[i], m)          # deterministic FIPS 203 Encaps_internal
    ans = {}
    for S in ctx.subsets:
        j = S[0]; leaf = T.GGMKey(seeds[j][S]).eval(i); sh, _ = T.comps(ctx, S, leaf)
        u, _ = M.parse_ct(c); ans[S] = M.intt(M.dotv(sh, [M.ntt(x) for x in u]))
    K2, st, w = T.combine(pool, i, c, ans)
    out["vectors"].append(dict(i=i, m=hx(m), ct_sha3=hx(T.sha3(c)), K=hx(Kk), K_threshold=hx(K2), ok=(K2 == Kk),
        partials_sha3={str(S): hx(T.sha3(enc_poly2(d))) for S, d in ans.items()}))
    full["vectors"].append(dict(i=i, m=hx(m), ct=hx(c), K=hx(Kk), K_threshold=hx(K2), ok=(K2 == Kk),
        partials={str(S): d for S, d in ans.items()}, partials_encoding="256 coefficients, normal domain, mod q",
        w=w, request_message=hx(T.D_REQ + ctx.pid + T.u64(i) + T.sha3(c))))
json.dump(out, open("kat_tkem_ot_v1.json", "w"), indent=1)
json.dump(full, open("kat_tkem_ot_v1_full.json", "w"), indent=1)
print(all(v["ok"] for v in out["vectors"]), out["merkle_root"][:16], [e[:12] for e in out["ek_sha3"]])
# second run must reproduce byte for byte
ctx2 = T.Ctx(1024, 5, 3, 16, 4, b"KAT-1"); s2 = T.dkg(ctx2, det=b"KAT-1-dkg"); p2, _ = T.build_pool(ctx2, s2)
print("reproducible:", p2.root == pool.root)

# self-check: the full file is consistent with the hash-only file
for v, vf in zip(out["vectors"], full["vectors"]):
    assert v["ct_sha3"] == hx(T.sha3(bytes.fromhex(vf["ct"])))
    for S, d in vf["partials"].items(): assert v["partials_sha3"][S] == hx(T.sha3(enc_poly2(d)))
for S, sd in full["subset_seed"].items(): assert out["subset_seed_sha3"][S] == hx(T.sha3(bytes.fromhex(sd)))
for e, kf in zip(out["ek_sha3"], full["keys"]): assert e == hx(T.sha3(bytes.fromhex(kf["ek"])))
print("full KAT consistent with hash KAT")
