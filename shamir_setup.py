"""
TKEM-S setup (Shamir variant): VSS-style dealing of one-time ML-KEM keys with abort-and-blame.

Roles: n = 2t-1 parties, each is both a dealer and a receiver.  Per key i, dealer j:
    samples small s_j, e_j; publishes T_{j,i} = A_i s_j + e_j  (NTT domain);
    Shamir-shares BOTH s_j and e_j (degree t-1, coefficient-wise) -> receiver l gets (sigma_{j,l,i}, eps_{j,l,i}).
Final key i:  ek_i = sum_j T_{j,i} || rho_i ;  party l's share = sum_j sigma_{j,l,i}.

What the protocol has to guarantee (and what the tests below try to break):
  (R) rogue key:  a corrupt dealer must not be able to choose T_j after seeing the honest T_h   -> commit-reveal of T_j.
  (C) consistency: shares of every accepted dealer lie on ONE degree t-1 polynomial for s and for e, and
        A*s_j + e_j = T_j.  Checked with random projections (soundness q^-m), disputes resolved by opening.
  (B) blame:      every abort provably blames >= 1 corrupt party (never an honest one) -> at most t-1 aborts.
  (S) smallness:  NOT proven in setup.  A dealer with large e or s only causes decryption failures (DoS);
        detected by sampling test decryptions, blamed by opening that key.
Assumptions: synchronous network, authenticated broadcast, signed private messages (ML-DSA-44), static corruption
of <= t-1 parties, ML-DSA/SHA3/SHAKE secure.  No timing/side-channel protection (pure Python).
"""
import os, random, itertools, hashlib, struct
from cryptography.hazmat.primitives.asymmetric import mldsa
from cryptography.exceptions import InvalidSignature
import mlkem_threshold as M
import tkem_ref as T

Q = M.Q
SR = random.SystemRandom()
def DS(x): return b"TKEM-S/v1/" + x + b"\x00"
D_R0, D_RHO, D_RHOI, D_COMT, D_COMC, D_SIG, D_CH = DS(b"r0"), DS(b"rho"), DS(b"rho-key"), DS(b"T-commit"), DS(b"share-commit"), DS(b"share-sig"), DS(b"challenge")

class SetupAbort(Exception):
    def __init__(s, reason, blamed): super().__init__(f"{reason}; blamed={sorted(blamed)}"); s.reason, s.blamed = reason, set(blamed)

def sha3(x): return hashlib.sha3_256(x).digest()
def shake(x, n): return hashlib.shake_256(x).digest(n)

# ---------------------------------------------------------------- algebra helpers
def small_poly(p):
    return [1 if b < p else (Q - 1 if b < 2 * p else 0) for b in os.urandom(256)]

def lagrange_at(xs, x0):
    out = []
    for a in xs:
        num = den = 1
        for b in xs:
            if b != a: num = num * (x0 - b) % Q; den = den * (a - b) % Q
        out.append(num * pow(den, -1, Q) % Q)
    return out

def share_polys(secret, t, ids):
    """secret: k NTT polys.  Returns {id: k polys}: coefficient-wise Shamir, degree t-1, constant term = secret."""
    k = len(secret); out = {x: [[0] * 256 for _ in range(k)] for x in ids}
    for v in range(k):
        for pos in range(256):
            coef = [secret[v][pos]] + [SR.randrange(Q) for _ in range(t - 1)]
            for x in ids:
                y = 0
                for c in reversed(coef): y = (y * x + c) % Q
                out[x][v][pos] = y
    return out

def interp0(points, t):
    """points {x: k polys}; value at 0 from the first t points."""
    xs = list(points)[:t]; lam = lagrange_at(xs, 0); k = len(points[xs[0]])
    return [[sum(l * points[x][v][pos] for l, x in zip(lam, xs)) % Q for pos in range(256)] for v in range(k)]

def flat(polys): return [c for p in polys for c in p]
def enc_polys(polys): return b"".join(M.enc(p, 12) for p in polys)
def enc_sh(x): return enc_polys(x[0]) + enc_polys(x[1]) + enc_polys(x[2])
def enc_T(Tj): return b"".join(M.enc(poly, 12) for Ti in Tj for poly in Ti)

def proj_rows(seed, m, dim):
    rows = []
    for r in range(m):
        out, ctr = [], 0
        while len(out) < dim:
            buf = shake(seed + bytes([r]) + ctr.to_bytes(4, "big"), 4 * dim); ctr += 1
            for a in range(0, len(buf) - 1, 2):
                v = buf[a] | (buf[a + 1] << 8)
                if v < 3329 * 19: out.append(v % Q)
                if len(out) == dim: break
        rows.append(out)
    return rows
def project(rows, vec): return [sum(a * b for a, b in zip(r, vec)) % Q for r in rows]
def ymask(Brows, cs, sg, mu):
    """round r: <B_r, sigma_l + c_r * mu_l>.  mu is a uniform mask polynomial, so the interpolated value hides <B_r, s>."""
    f, g = flat(sg), flat(mu)
    return [sum(b * (x + c * y) for b, x, y in zip(B_, f, g)) % Q for B_, c in zip(Brows, cs)]

def on_poly(points, deg):
    """points {x: vector}; True iff all lie on one polynomial of degree <= deg (needs > deg+1 points to be meaningful)."""
    xs = list(points); base = xs[:deg + 1]
    for x in xs[deg + 1:]:
        lam = lagrange_at(base, x); L = len(points[base[0]])
        if any(sum(l * points[b][c] for l, b in zip(lam, base)) % Q != points[x][c] for c in range(L)): return False
    return True

# ---------------------------------------------------------------- configuration and keys
class Cfg:
    def __init__(s, level, t, p, size, label=b""):
        s.level, s.t, s.p, s.size, s.label = level, t, p, size, label
        s.L = T.set_level(level); s.k = s.L["k"]
        s.pid = sha3(DS(b"pool") + struct.pack(">HBBI", level, t, p, size) + label)
        s.rho = None; s._A = {}
    def A(s, i):
        if i not in s._A: T.set_level(s.level); s._A[i] = M.gen_A(shake(D_RHOI + s.rho + i.to_bytes(8, "big"), 32))
        return s._A[i]
    def rho_i(s, i): return shake(D_RHOI + s.rho + i.to_bytes(8, "big"), 32)

def new_signers(ids): return {j: mldsa.MLDSA44PrivateKey.generate() for j in ids}

# ---------------------------------------------------------------- one setup attempt
def setup_attempt(cfg, ids, sks, beh=None, commit_reveal=True, m=12):
    """Runs the whole setup among `ids`.  beh[id] = dict of misbehaviours.  Returns result dict or raises SetupAbort."""
    beh = beh or {}; t, P, k, n = cfg.t, cfg.size, cfg.k, len(ids)
    assert n >= 2 * t - 1
    B = lambda j, key, default=None: beh.get(j, {}).get(key, default)
    pks = {j: sks[j].public_key() for j in ids}
    T.set_level(cfg.level)
    # ---- round 0: joint randomness for the matrices (commit-reveal, one honest party makes rho uniform)
    r0 = {j: os.urandom(32) for j in ids}; c0 = {j: sha3(D_R0 + cfg.pid + bytes([j]) + r0[j]) for j in ids}
    for j in ids:
        if B(j, "withhold_r0"): raise SetupAbort("round 0: no reveal", {j})
    cfg.rho = shake(D_RHO + cfg.pid + b"".join(r0[j] for j in sorted(ids)), 32); cfg._A = {}
    # ---- phase 1: dealing
    Tm, shares, commits, sigs, sent = {}, {}, {}, {}, {}
    def deal(j, forced_T=None):
        Tj, sh_sent, sh_comm, cm = [], {l: [] for l in ids}, {l: [] for l in ids}, {l: [] for l in ids}
        for i in range(P):
            s = [M.ntt(small_poly(cfg.p)) for _ in range(k)]
            e = [M.ntt(small_poly(cfg.p)) for _ in range(k)]
            if B(j, "large_e"): e = [[SR.randrange(Q) for _ in range(256)] for _ in range(k)]      # not small, but consistently shared
            Ti = [M.add(a, b) for a, b in zip(M.matvec(cfg.A(i), s), e)]
            ss, es = share_polys(s, t, ids), share_polys(e, t, ids)
            ms = share_polys([[SR.randrange(Q) for _ in range(256)] for _ in range(k)], t, ids)   # uniform mask polynomial, hides B*s in the projections
            for l in ids:
                good = (ss[l], es[l], ms[l]); sent_v = good
                if B(j, "offpoly_to") == l and i == 0:                           # committed AND sent inconsistent share
                    bad = [list(x) for x in ss[l]]; bad[0][0] = (bad[0][0] + 1) % Q; good = sent_v = (bad, es[l], ms[l])
                if B(j, "offpoly_mask_to") == l and i == 0:                      # tries to hide the inconsistency with the mask (guessing c=1)
                    bad = [list(x) for x in ss[l]]; bad[0][0] = (bad[0][0] + 1) % Q
                    bm = [list(x) for x in ms[l]]; bm[0][0] = (bm[0][0] - 1) % Q; good = sent_v = (bad, es[l], bm)
                if B(j, "bad_share_to") == l and i == 0:                         # committed to the consistent one, sends another
                    bad = [list(x) for x in ss[l]]; bad[0][0] = (bad[0][0] + 1) % Q; sent_v = (bad, es[l], ms[l])
                sh_comm[l].append(good); sh_sent[l].append(sent_v)
                cm[l].append(sha3(D_COMC + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + enc_sh(good)))
            Tj.append(Ti)
        return Tj, sh_sent, sh_comm, cm
    dealt = {}
    for j in ids: dealt[j] = deal(j)
    if not commit_reveal:
        # NAIVE variant (attack demo): T_j are published one after another; a rushing corrupt dealer sees the others first.
        for j in ids:
            if B(j, "cancel"):
                honest = [h for h in ids if h != j]
                Tsum = [[[0] * 256 for _ in range(k)] for _ in range(P)]
                for h in honest:
                    for i in range(P): Tsum[i] = [M.add(a, b) for a, b in zip(Tsum[i], dealt[h][0][i])]
                s_adv, Tfake, e_big = [], [], []
                for i in range(P):
                    sa = [M.ntt(small_poly(cfg.p)) for _ in range(k)]; ea = [M.ntt(small_poly(cfg.p)) for _ in range(k)]
                    target = [M.add(a, b) for a, b in zip(M.matvec(cfg.A(i), sa), ea)]
                    Tc = [M.sub(a, b) for a, b in zip(target, Tsum[i])]                   # cancels everybody else
                    eb = [M.sub(a, b) for a, b in zip(Tc, M.matvec(cfg.A(i), sa))]       # e* = Tc - A*s_adv  (large, consistent)
                    s_adv.append(sa); Tfake.append(Tc); e_big.append(eb)
                sh_sent = {l: [] for l in ids}; cm = {l: [] for l in ids}
                for i in range(P):
                    ss, es = share_polys(s_adv[i], t, ids), share_polys(e_big[i], t, ids)
                    ms = share_polys([[SR.randrange(Q) for _ in range(256)] for _ in range(k)], t, ids)
                    for l in ids:
                        sh_sent[l].append((ss[l], es[l], ms[l]))
                        cm[l].append(sha3(D_COMC + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + enc_sh((ss[l], es[l], ms[l]))))
                dealt[j] = (Tfake, sh_sent, {l: list(sh_sent[l]) for l in ids}, cm)
                beh.setdefault(j, {})["s_adv"] = s_adv
    else:
        comT = {j: sha3(D_COMT + cfg.pid + bytes([j]) + enc_T(dealt[j][0])) for j in ids}
        revealed = {}
        for j in ids:                                                             # reveal phase (after all commitments are public)
            if B(j, "withhold_reveal"): raise SetupAbort("reveal withheld", {j})
            Tj = dealt[j][0]
            if B(j, "cancel"):                                                    # tries to change T after having seen the others
                honest = [h for h in ids if h != j]
                Tsum = [[[0] * 256 for _ in range(k)] for _ in range(P)]
                for h in honest:
                    for i in range(P): Tsum[i] = [M.add(a, b) for a, b in zip(Tsum[i], dealt[h][0][i])]
                Tj = []
                for i in range(P):
                    sa = [M.ntt(small_poly(cfg.p)) for _ in range(k)]; ea = [M.ntt(small_poly(cfg.p)) for _ in range(k)]
                    target = [M.add(a, b) for a, b in zip(M.matvec(cfg.A(i), sa), ea)]
                    Tj.append([M.sub(a, b) for a, b in zip(target, Tsum[i])])
            chk = sha3(D_COMT + cfg.pid + bytes([j]) + enc_T(Tj))
            if chk != comT[j]: raise SetupAbort("revealed T does not match its commitment", {j})
            revealed[j] = Tj
    # signatures on what was SENT to each receiver
    for j in ids:
        _, sh_sent, sh_comm, cm = dealt[j]
        for l in ids:
            for i in range(P):
                msg = D_SIG + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + sha3(enc_sh(sh_sent[l][i]))
                sigs[(j, l, i)] = sks[j].sign(msg)
    # ---- phase 3: receivers verify what they got against the public commitments; complaints carry the signed message
    for j in ids:
        _, sh_sent, sh_comm, cm = dealt[j]
        for l in ids:
            for i in range(P):
                rec = sha3(D_COMC + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + enc_sh(sh_sent[l][i]))
                complain = (rec != cm[l][i]) or (B(l, "false_complaint") == j)
                if complain:
                    msg = D_SIG + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + sha3(enc_sh(sh_sent[l][i]))
                    try: pks[j].verify(sigs[(j, l, i)], msg); signed_ok = True
                    except InvalidSignature: signed_ok = False
                    if signed_ok and rec != cm[l][i]: raise SetupAbort(f"dealer {j} signed a share for {l} (key {i}) that differs from its commitment", {j})
                    if rec == cm[l][i]: raise SetupAbort(f"complaint of {l} against {j} is false (signed share matches commitment)", {l})
    # ---- phase 4: random projections, published by every receiver for every dealer
    Tfin = revealed if commit_reveal else {j: dealt[j][0] for j in ids}
    ch = sha3(D_CH + cfg.pid + b"".join(sigs[(j, l, 0)] for j in ids for l in ids))      # challenge fixed AFTER all signed shares exist
    dim = k * 256; R = m
    Brows = [proj_rows(ch + b"B" + bytes([r]), 1, dim)[0] for r in range(R)]                    # one row per round
    cs = [int.from_bytes(shake(ch + b"c" + bytes([r]), 4), "big") % (Q - 1) + 1 for r in range(R)]  # nonzero challenge scalar per round
    rowsC = proj_rows(ch + b"C", m, dim)
    pub = {}
    for j in ids:
        _, sh_sent, _, _ = dealt[j]
        for i in range(P):
            Yp, Zp = {}, {}
            for l in ids:
                sg, ep, mu = sh_sent[l][i]
                tau = [M.add(a, b) for a, b in zip(M.matvec(cfg.A(i), sg), ep)]
                Yp[l], Zp[l] = ymask(Brows, cs, sg, mu), project(rowsC, flat(tau))
                if B(l, "lie_Y") == j and i == 0: Yp[l] = [(x + 1) % Q for x in Yp[l]]
            pub[(j, i)] = (Yp, Zp)
    disputed = []
    for j in ids:
        for i in range(P):
            Yp, Zp = pub[(j, i)]; CT = project(rowsC, flat(Tfin[j][i]))
            ok = all(on_poly({l: [Yp[l][r]] for l in ids}, t - 1) for r in range(R)) and on_poly({**Zp, 0: CT}, t - 1)
            if not ok: disputed.append((j, i))
    if disputed:
        blamed = set()
        for j, i in {d for d in disputed}:
            blamed |= resolve_dispute(cfg, ids, j, i, dealt[j], Tfin[j][i], pub[(j, i)], (Brows, cs), rowsC, sks, m)
        raise SetupAbort("dispute resolved by opening", blamed)
    # ---- accepted
    eks, party_shares = [], {l: [] for l in ids}
    for i in range(P):
        th = [[0] * 256 for _ in range(k)]
        for j in ids: th = [M.add(a, b) for a, b in zip(th, Tfin[j][i])]
        eks.append(b"".join(M.enc(x, 12) for x in th) + cfg.rho_i(i))
        for l in ids:
            acc = [[0] * 256 for _ in range(k)]
            for j in ids: acc = [M.add(a, b) for a, b in zip(acc, dealt[j][1][l][i][0])]
            party_shares[l].append(acc)
    return dict(cfg=cfg, ids=list(ids), eks=eks, shares=party_shares, dealt=dealt, T=Tfin, beh=beh)

def resolve_dispute(cfg, ids, j, i, dealer_data, Tji, pubji, rowsBc, rowsC, sks, m):
    """Dealer j opens everything it dealt for key i (the run is discarded afterwards, so nothing is lost by exposing it).
    Verdict: dealer blamed if its opening is inconsistent; otherwise every receiver whose published values differ from the
    recomputation is blamed."""
    t, k = cfg.t, cfg.k; _, sh_sent, sh_comm, cm = dealer_data; Yp, Zp = pubji; Brows, cs = rowsBc
    if sks is None: return {j}
    opened = {}
    for l in ids:
        sg, ep, mu = sh_comm[l][i]                                            # a dealer can only open what it committed to
        if sha3(D_COMC + cfg.pid + bytes([j, l]) + i.to_bytes(8, "big") + enc_sh((sg, ep, mu))) != cm[l][i]: return {j}
        opened[l] = (sg, ep, mu)
    pts_s = {l: opened[l][0] for l in ids}; pts_e = {l: opened[l][1] for l in ids}
    flat_ok = on_poly({l: flat(pts_s[l]) for l in ids}, t - 1) and on_poly({l: flat(pts_e[l]) for l in ids}, t - 1) and on_poly({l: flat(opened[l][2]) for l in ids}, t - 1)
    s0, e0 = interp0(pts_s, t), interp0(pts_e, t)
    rel_ok = [M.add(a, b) for a, b in zip(M.matvec(cfg.A(i), s0), e0)] == Tji
    if not (flat_ok and rel_ok): return {j}
    blamed = set()
    for l in ids:
        tau = [M.add(a, b) for a, b in zip(M.matvec(cfg.A(i), opened[l][0]), opened[l][1])]
        if ymask(Brows, cs, opened[l][0], opened[l][2]) != Yp[l] or project(rowsC, flat(tau)) != Zp[l]: blamed.add(l)
    return blamed or {j}

def setup_with_restarts(cfg, ids, sks, beh=None, commit_reveal=True, m=12, spare=None, log=None):
    """Abort-and-blame loop: blamed parties are replaced by fresh parties (new ids), the aborted run is discarded."""
    ids = list(ids); beh = dict(beh or {}); spare = list(spare or range(max(ids) + 1, max(ids) + 20)); attempts = 0; blamed_all = set()
    while True:
        attempts += 1
        try:
            res = setup_attempt(cfg, ids, sks, beh, commit_reveal, m); res["attempts"] = attempts; res["blamed_all"] = blamed_all; return res
        except SetupAbort as e:
            blamed_all |= e.blamed
            if log is not None: log.append(f"attempt {attempts}: {e}")
            for b in e.blamed:
                ids.remove(b); new = spare.pop(0); ids.append(new); sks[new] = mldsa.MLDSA44PrivateKey.generate(); beh.pop(b, None)
            ids.sort()
            if attempts > 8: raise

# ---------------------------------------------------------------- decryption
def decaps_shamir(res, i, c, responders, sk=None, require_sig=None):
    cfg = res["cfg"]; T.set_level(cfg.level); ek = res["eks"][i]; u, v = M.parse_ct(c); un = [M.ntt(x) for x in u]
    lam = lagrange_at(list(responders), 0); w = v
    for L, l in zip(lam, responders):
        d = M.intt(M.dotv(res["shares"][l][i], un)); w = M.sub(w, [x * L % Q for x in d])
    m_ = M.enc(M.compress(w, 1), 1); Kp, rp = M.G(m_ + M.H(ek))
    return (Kp if M.kpke_encrypt(ek, m_, rp) == c else None), w

def open_key_and_blame(res, i):
    """After a failed test decryption of key i: every dealer opens its dealing of key i; blame dealers whose opening is
    inconsistent or whose secret/error is not small (smallness is checked HERE, it is not checked in setup)."""
    cfg = res["cfg"]; ids = res["ids"]; t = cfg.t; blamed = set(); T.set_level(cfg.level)
    for j in ids:
        _, sh_sent, sh_comm, cm = res["dealt"][j]
        pts_s = {l: sh_comm[l][i][0] for l in ids}; pts_e = {l: sh_comm[l][i][1] for l in ids}
        if not (on_poly({l: flat(pts_s[l]) for l in ids}, t - 1) and on_poly({l: flat(pts_e[l]) for l in ids}, t - 1)): blamed.add(j); continue
        s0, e0 = interp0(pts_s, t), interp0(pts_e, t)
        if [M.add(a, b) for a, b in zip(M.matvec(cfg.A(i), s0), e0)] != res["T"][j][i]: blamed.add(j); continue
        for poly in [M.intt(x) for x in s0] + [M.intt(x) for x in e0]:
            if any(0 < (x if x <= Q // 2 else Q - x) > 1 for x in poly): blamed.add(j); break
    return blamed
