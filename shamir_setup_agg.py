"""
TKEM-S setup v2 ("aggregate-only"): the individual contributions T_j = A s_j + e_j are NEVER published.

Idea (suggested in the V6 review): every party l holds aggregated shares sigma_l = sum_j sigma_{j,l}, eps_l = sum_j eps_{j,l}.
U(X) = A S(X) + E(X) is a polynomial of degree t-1 with U(0) = A s + e = T (the public key) and U(l) = A sigma_l + eps_l = tau_l.
Parties publish tau_l; T is the interpolation at 0.  Everything published is a function of (T, coalition view) -> the only MLWE instance
the adversary sees is the SUM of the honest contributions (variance t*v), not t separate weaker instances, and no commit-reveal of
T_j is needed because the honest T_h is never visible, so a rogue dealer cannot cancel it.

What still has to be checked, and how:
  (C) every dealer's sharing of s_j and of e_j is a polynomial of degree <= t-1 (nothing else is needed: A s_j + e_j is then automatic).
      Check: R rounds of MASKED random projections of the vector (sigma_l || eps_l):   y_{l,r} = <B_r, sigma_l||eps_l> + mu_{l,r}
      where mu_r is a fresh uniform scalar shared by the dealer (degree t-1) and committed BEFORE B_r is derived.
      Soundness: <= 1/q per round (B_r uniform after commitment).  Hiding: y_r(0) = <B_r, s||e> + mu_{0,r} is uniform.
  (T) parties publish tau_l; all n must lie on a polynomial of degree t-1; otherwise dispute by opening (the aborted run is discarded).
  (S) smallness of s_j,e_j is NOT checked in setup (sampling + opening, as before).
"""
import os, random, itertools, struct
from cryptography.exceptions import InvalidSignature
import mlkem_threshold as M
import tkem_ref as T
import shamir_setup as S
from shamir_setup import (Q, SR, sha3, shake, small_poly, lagrange_at, share_polys, interp0, flat, enc_polys, enc_sh, proj_rows, on_poly,
                          SetupAbort, new_signers, Cfg, D_R0, D_RHO, D_COMC, D_SIG, D_CH)

def share_vec(vec, t, ids):
    """Shamir-share a vector over Z_q coefficient-wise."""
    out = {x: [] for x in ids}
    for v in vec:
        coef = [v] + [SR.randrange(Q) for _ in range(t - 1)]
        for x in ids:
            y = 0
            for c in reversed(coef): y = (y * x + c) % Q
            out[x].append(y)
    return out

def ymask(Brows, vec, mu):
    """y_r = <B_r, vec> + mu_r."""
    return [(sum(b * x for b, x in zip(B_, vec)) + m_) % Q for B_, m_ in zip(Brows, mu)]

def enc_sh3(x): return enc_polys(x[0]) + enc_polys(x[1]) + b"".join(v.to_bytes(2, "big") for v in x[2])

def setup_attempt(cfg, ids, sks, beh=None, R=16):
    beh = beh or {}; t, P, k, n = cfg.t, cfg.size, cfg.k, len(ids); assert n >= 2 * t - 1
    B = lambda j, key, default=None: beh.get(j, {}).get(key, default)
    pks = {j: sks[j].public_key() for j in ids}; T.set_level(cfg.level)
    # round 0 (matrix randomness)
    r0 = {j: os.urandom(32) for j in ids}
    for j in ids:
        if B(j, "withhold_r0"): raise SetupAbort("round 0: no reveal", {j})
    cfg.rho = shake(D_RHO + cfg.pid + b"".join(r0[j] for j in sorted(ids)), 32); cfg._A = {}
    # dealing: shares of s, e and of the mask scalars; private signed messages + public commitments
    dealt = {}
    for j in ids:
        sent = {l: [] for l in ids}; comm = {l: [] for l in ids}; cm = {l: [] for l in ids}; secrets = []
        for i in range(P):
            s = [M.ntt(small_poly(cfg.p)) for _ in range(k)]; e = [M.ntt(small_poly(cfg.p)) for _ in range(k)]
            if B(j, "large_e"): e = [[SR.randrange(Q) for _ in range(256)] for _ in range(k)]
            ss, es = share_polys(s, t, ids), share_polys(e, t, ids); ms = share_vec([SR.randrange(Q) for _ in range(R)], t, ids)
            secrets.append((s, e))
            for l in ids:
                good = (ss[l], es[l], ms[l]); sv = good
                if B(j, "offpoly_to") == l and i == 0:
                    bad = [list(x) for x in ss[l]]; bad[0][0] = (bad[0][0] + 1) % Q; good = sv = (bad, es[l], ms[l])
                if B(j, "offpoly_eps_to") == l and i == 0:                      # inconsistency in the error sharing only
                    bad = [list(x) for x in es[l]]; bad[1][5] = (bad[1][5] + 1) % Q; good = sv = (ss[l], bad, ms[l])
                if B(j, "offpoly_mask_to") == l and i == 0:                     # tries to hide the inconsistency inside the mask
                    bad = [list(x) for x in ss[l]]; bad[0][0] = (bad[0][0] + 1) % Q
                    bm = list(ms[l]); bm[0] = (bm[0] - 1) % Q; good = sv = (bad, es[l], bm)
                if B(j, "bad_share_to") == l and i == 0:
                    bad = [list(x) for x in ss[l]]; bad[0][0] = (bad[0][0] + 1) % Q; sv = (bad, es[l], ms[l])
                comm[l].append(good); sent[l].append(sv)
                cm[l].append(sha3(D_COMC + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + enc_sh3(good)))
        dealt[j] = dict(sent=sent, comm=comm, cm=cm, secrets=secrets)
    sigs = {}
    for j in ids:
        for l in ids:
            for i in range(P):
                msg = D_SIG + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + sha3(enc_sh3(dealt[j]["sent"][l][i]))
                sigs[(j, l, i)] = sks[j].sign(msg)
    # complaints
    for j in ids:
        for l in ids:
            for i in range(P):
                rec = sha3(D_COMC + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + enc_sh3(dealt[j]["sent"][l][i]))
                if rec != dealt[j]["cm"][l][i] or B(l, "false_complaint") == j:
                    msg = D_SIG + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + sha3(enc_sh3(dealt[j]["sent"][l][i]))
                    try: pks[j].verify(sigs[(j, l, i)], msg); ok = True
                    except InvalidSignature: ok = False
                    if ok and rec != dealt[j]["cm"][l][i]: raise SetupAbort(f"dealer {j} signed a share for {l} (key {i}) differing from its commitment", {j})
                    if rec == dealt[j]["cm"][l][i]: raise SetupAbort(f"complaint of {l} against {j} is false", {l})
    # masked projections: rows derived AFTER every signed share exists
    ch = sha3(D_CH + cfg.pid + b"".join(sigs[(j, l, 0)] for j in ids for l in ids)); dim = 2 * k * 256
    Brows = [proj_rows(ch + b"B" + bytes([r]), 1, dim)[0] for r in range(R)]
    pub = {}; bad = []
    for j in ids:
        for i in range(P):
            Yp = {}
            for l in ids:
                sg, ep, mu = dealt[j]["sent"][l][i]; Yp[l] = ymask(Brows, flat(sg) + flat(ep), mu)
                if B(l, "lie_Y") == j and i == 0: Yp[l] = [(x + 1) % Q for x in Yp[l]]
            pub[(j, i)] = Yp
            if not all(on_poly({l: [Yp[l][r]] for l in ids}, t - 1) for r in range(R)): bad.append((j, i))
    if bad:
        blamed = set()
        for j, i in set(bad): blamed |= resolve_dispute(cfg, ids, j, i, dealt[j], pub[(j, i)], Brows)
        raise SetupAbort("dispute resolved by opening", blamed)
    # aggregated shares and tau publication
    agg_s = {l: [] for l in ids}; tau_true = {l: [] for l in ids}
    for i in range(P):
        for l in ids:
            ssum = [[0] * 256 for _ in range(k)]; esum = [[0] * 256 for _ in range(k)]
            for j in ids:
                sg, ep, _ = dealt[j]["sent"][l][i]
                ssum = [M.add(a, b) for a, b in zip(ssum, sg)]; esum = [M.add(a, b) for a, b in zip(esum, ep)]
            agg_s[l].append(ssum); tau_true[l].append([M.add(a, b) for a, b in zip(M.matvec(cfg.A(i), ssum), esum)])
    tau_pub = {l: [list(map(list, x)) for x in tau_true[l]] for l in ids}
    for l in ids:
        if B(l, "lie_tau"): tau_pub[l][0][0][0] = (tau_pub[l][0][0][0] + 1) % Q
    for i in range(P):
        if not on_poly({l: flat(tau_pub[l][i]) for l in ids}, t - 1):
            # inconsistent: every party opens its row of the (committed, signed) shares; the run is discarded afterwards
            liars = {l for l in ids if tau_pub[l][i] != tau_true[l][i]}
            raise SetupAbort("tau inconsistency resolved by opening", liars or set(ids[:1]))
    eks = []
    for i in range(P):
        th = interp0({l: tau_pub[l][i] for l in ids}, t)
        eks.append(b"".join(M.enc(x, 12) for x in th) + cfg.rho_i(i))
    return dict(cfg=cfg, ids=list(ids), eks=eks, shares=agg_s, dealt=dealt, beh=beh, pub=pub, tau=tau_pub)

def resolve_dispute(cfg, ids, j, i, dd, Yp, Brows):
    t = cfg.t; opened = {}
    for l in ids:
        sg, ep, mu = dd["comm"][l][i]
        if sha3(D_COMC + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + enc_sh3((sg, ep, mu))) != dd["cm"][l][i]: return {j}
        opened[l] = (sg, ep, mu)
    ok = (on_poly({l: flat(opened[l][0]) + flat(opened[l][1]) for l in ids}, t - 1) and on_poly({l: opened[l][2] for l in ids}, t - 1))
    if not ok: return {j}
    blamed = {l for l in ids if ymask(Brows, flat(opened[l][0]) + flat(opened[l][1]), opened[l][2]) != Yp[l]}
    return blamed or {j}

def setup_with_restarts(cfg, ids, sks, beh=None, R=16, spare=None, log=None):
    ids = list(ids); beh = dict(beh or {}); spare = list(spare or range(max(ids) + 1, max(ids) + 20)); attempts = 0; blamed_all = set()
    from cryptography.hazmat.primitives.asymmetric import mldsa
    while True:
        attempts += 1
        try:
            res = setup_attempt(cfg, ids, sks, beh, R); res["attempts"] = attempts; res["blamed_all"] = blamed_all; return res
        except SetupAbort as e:
            blamed_all |= e.blamed
            if log is not None: log.append(f"attempt {attempts}: {e}")
            for b in e.blamed:
                ids.remove(b); new = spare.pop(0); ids.append(new); sks[new] = mldsa.MLDSA44PrivateKey.generate(); beh.pop(b, None)
            ids.sort()
            if attempts > 8: raise

def open_key_and_blame(res, i):
    """Dealers open key i; blame inconsistent sharings or non-small s, e (smallness is checked here and not in setup)."""
    cfg = res["cfg"]; ids = res["ids"]; t = cfg.t; blamed = set()
    for j in ids:
        comm = res["dealt"][j]["comm"]
        pts_s = {l: comm[l][i][0] for l in ids}; pts_e = {l: comm[l][i][1] for l in ids}
        if not (on_poly({l: flat(pts_s[l]) for l in ids}, t - 1) and on_poly({l: flat(pts_e[l]) for l in ids}, t - 1)): blamed.add(j); continue
        s0, e0 = interp0(pts_s, t), interp0(pts_e, t)
        for poly in [M.intt(x) for x in s0] + [M.intt(x) for x in e0]:
            if any(0 < (x if x <= Q // 2 else Q - x) > 1 for x in poly): blamed.add(j); break
    return blamed
