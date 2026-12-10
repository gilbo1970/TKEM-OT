"""
TKEM-OT v1 -- reference implementation of threshold ML-KEM with one-time threshold keys.

Pure Python, readability over speed, NOT constant time, NOT for production.  Purpose: (1) make the
specification executable, (2) generate known-answer tests, (3) host the adversarial tests.

Everything is parameterised by the ML-KEM level (768 or 1024).  The FIPS 203 primitives are taken
from mlkem_threshold.py (already cross-checked against the `cryptography` library).

Wire/byte conventions (all integers big-endian):
  encS(S)  = u8(|S|) || u8(party_1) || ... || u8(party_|S|)           (parties sorted ascending, 1-based)
  u64(i)   = 8-byte key index
  DOM(x)   = b"TKEM-OT/v1/" || x || 0x00                               (domain tag; none contains 0x00,
                                                                         so the set of tags is prefix-free)
"""
import hashlib, os, itertools, struct, json
from cryptography.hazmat.primitives.asymmetric import mlkem, mldsa
from cryptography.exceptions import InvalidSignature
import mlkem_threshold as M

Q = M.Q
LEVELS = {768: dict(k=3, du=10, dv=4, lib_pub=mlkem.MLKEM768PublicKey, ek=1184, ct=1088),
          1024: dict(k=4, du=11, dv=5, lib_pub=mlkem.MLKEM1024PublicKey, ek=1568, ct=1568)}
DEPTH = 20                                               # GGM tree depth: up to 2^20 keys per subset

def set_level(level):
    L = LEVELS[level]; M.KK, M.DU, M.DV = L["k"], L["du"], L["dv"]; return L

def DOM(x): return b"TKEM-OT/v1/" + x + b"\x00"
D_GGM, D_COMP, D_DKGC, D_DKGS, D_CONTRIB = DOM(b"ggm"), DOM(b"comp"), DOM(b"dkg-commit"), DOM(b"dkg-seed"), DOM(b"contrib")
D_RHO, D_PID, D_REQ, D_HDR = DOM(b"rho"), DOM(b"pool-id"), DOM(b"request"), DOM(b"pool-header")
D_RHOK, D_BURN = DOM(b"rho-key"), DOM(b"burn-receipt")
ALL_TAGS = [D_GGM, D_COMP, D_DKGC, D_DKGS, D_CONTRIB, D_RHO, D_PID, D_REQ, D_HDR, D_RHOK, D_BURN]

def sha3(x): return hashlib.sha3_256(x).digest()
def shake(x, n): return hashlib.shake_256(x).digest(n)
def u64(i): return struct.pack(">Q", i)
def encS(S): return bytes([len(S)]) + bytes(S)

# ------------------------------------------------------------------ GGM puncturable PRF (forward secrecy)
def _child(seed, bit): return shake(D_GGM + seed + bytes([bit]), 32)

class Punctured(Exception): pass

class GGMKey:
    """State = list of (depth, prefix, seed): the subtree of all indices whose top `depth` bits equal `prefix`."""
    def __init__(s, root): s.nodes = [(0, 0, root)]
    def _find(s, i):
        for k, (d, p, seed) in enumerate(s.nodes):
            if (i >> (DEPTH - d)) == p: return k
        return None
    def eval(s, i):
        k = s._find(i)
        if k is None: raise Punctured(f"index {i} has been punctured")
        d, p, seed = s.nodes[k]
        for b in range(DEPTH - d - 1, -1, -1): seed = _child(seed, (i >> b) & 1)
        return seed
    def puncture(s, i):
        k = s._find(i)
        if k is None: return
        d, p, seed = s.nodes.pop(k)
        for b in range(DEPTH - d - 1, -1, -1):           # keep the sibling subtree at every level
            bit = (i >> b) & 1
            level = DEPTH - b                              # depth of the child level
            pref = (i >> b) ^ 1
            s.nodes.append((level, pref, _child(seed, bit ^ 1)))
            seed = _child(seed, bit)
    def state_bytes(s): return 32 * len(s.nodes)

# ------------------------------------------------------------------ component sampling (chi, byte level)
def chi(leaf, pid, S, tag, j, p):
    """256 bytes -> 256 coefficients; byte b: +1 if b<p, -1 if p<=b<2p, else 0  => P(+1)=P(-1)=p/256 exactly."""
    B = shake(D_COMP + pid + encS(S) + leaf + tag + bytes([j]), 256)
    return [1 if x < p else (Q - 1 if x < 2 * p else 0) for x in B]

class Ctx:
    def __init__(s, level, n, t, p, size, label=b""):
        s.level, s.n, s.t, s.p, s.size = level, n, t, p, size
        s.L = set_level(level); s.k = s.L["k"]
        s.subsets = list(itertools.combinations(range(1, n + 1), n - t + 1))
        s.pid = sha3(D_PID + struct.pack(">HBBBI", level, n, t, p, size) + label)
        s.rho = None; s._A = {}; s.seed_hash = {}
    def set_rho(s, commits):
        s.rho = shake(D_RHO + s.pid + b"".join(commits[k] for k in sorted(commits)), 32)
    def rho_i(s, i): return shake(D_RHOK + s.pid + s.rho + u64(i), 32)       # every key has its own matrix A_i (no shared A)
    def A_for(s, i):
        if i not in s._A: set_level(s.level); s._A[i] = M.gen_A(s.rho_i(i))
        return s._A[i]

def comps(ctx, S, leaf):
    sh = [M.ntt(chi(leaf, ctx.pid, S, b"s", j, ctx.p)) for j in range(ctx.k)]
    eh = [M.ntt(chi(leaf, ctx.pid, S, b"e", j, ctx.p)) for j in range(ctx.k)]
    return sh, eh

def contribution(ctx, S, leaf, i):
    sh, eh = comps(ctx, S, leaf)
    return [M.add(a, b) for a, b in zip(M.matvec(ctx.A_for(i), sh), eh)]            # A_hat*s_S + e_S  (NTT domain)

# ------------------------------------------------------------------ setup phase 1: seed agreement (DKG without dealer)
class Abort(Exception):
    def __init__(s, msg, blamed=None): super().__init__(msg); s.blamed = set(blamed or ())

def dkg(ctx, det=None, equivocate=None, withhold=None):
    """Every holder j of subset S contributes 32 random bytes r_{S,j}, commits to it on a broadcast board, then reveals
    it to the other holders of S.  k_S = SHAKE(r_{S,j1} || ... ).  A holder that reveals something other than its
    commitment is caught; one honest contribution makes k_S uniform to everyone outside S."""
    r, commit = {}, {}
    for S in ctx.subsets:
        for j in S:
            r[(S, j)] = shake(det + encS(S) + bytes([j]), 32) if det else os.urandom(32)
            commit[(S, j)] = sha3(D_DKGC + ctx.pid + encS(S) + bytes([j]) + r[(S, j)])
    seeds = {l: {} for l in range(1, ctx.n + 1)}
    for S in ctx.subsets:
        for l in S:
            got = []
            for j in S:
                val = r[(S, j)]
                if withhold == (S, j): raise Abort(f"party {j} did not reveal its contribution for subset {S} (timeout) -> setup aborted, party {j} blamed")
                if equivocate == (S, j, l): val = os.urandom(32)       # cheater tells holder l something else
                if sha3(D_DKGC + ctx.pid + encS(S) + bytes([j]) + val) != commit[(S, j)]:
                    raise Abort(f"party {j} revealed a value that does not match its commitment (subset {S}, seen by {l})")
                got.append(val)
            seeds[l][S] = shake(D_DKGS + ctx.pid + encS(S) + b"".join(got), 32)
            ctx.seed_hash[S] = sha3(seeds[l][S])                  # published: hash of the subset seed, used only to verify a blame reveal
    ctx.set_rho(commit)
    return seeds

# ------------------------------------------------------------------ setup phase 2: contributions + agreement check
def enc_T(Tl): return b"".join(M.enc(x, 12) for T in Tl for x in T)

def build_pool(ctx, seeds, attack=None, agreement_check=True):
    """Each holder j of S computes T_{S,i} = A*s_{S,i}+e_{S,i} for every i and publishes (digest, T).  The aggregator sums one
    T per subset.  agreement_check=True: a subset is accepted only if ALL its holders published the same digest and
    the T used matches it.  agreement_check=False is the naive protocol (value of the lowest holder), kept to demonstrate
    the rogue-key attack."""
    keys = {l: {S: GGMKey(seeds[l][S]) for S in seeds[l]} for l in seeds}
    cache, board = {}, {}
    def honest_T(l, S):
        ck = (S, seeds[l][S])
        if ck not in cache: cache[ck] = [contribution(ctx, S, GGMKey(seeds[l][S]).eval(i), i) for i in range(ctx.size)]
        return cache[ck]
    corrupt = attack["corrupt"] if attack else set()
    for S in ctx.subsets:                                      # honest publications first (the attacker is rushing)
        for j in S:
            if j not in corrupt:
                T = honest_T(j, S); board[(S, j)] = (sha3(D_CONTRIB + encS(S) + enc_T(T)), T)
    if attack:                                                 # corrupt holders publish after seeing the board
        Sx = attack["S_star"]; low = lambda S: min(S)
        for S in ctx.subsets:                                  # ...honestly everywhere except S*
            for j in S:
                if j in corrupt and S != Sx:
                    T = honest_T(j, S); board[(S, j)] = (sha3(D_CONTRIB + encS(S) + enc_T(T)), T)
        sums = [[[0] * 256 for _ in range(ctx.k)] for _ in range(ctx.size)]
        for S in ctx.subsets:
            if S == Sx: continue
            T = board[(S, low(S))][1]                          # what the naive aggregator will use for S
            for i in range(ctx.size): sums[i] = [M.add(a, b) for a, b in zip(sums[i], T[i])]
        s_adv, Tfake = [], []
        for i in range(ctx.size):
            sh = [M.ntt(chi(os.urandom(32), ctx.pid, (0,), b"s", j, ctx.p)) for j in range(ctx.k)]
            eh = [M.ntt(chi(os.urandom(32), ctx.pid, (0,), b"e", j, ctx.p)) for j in range(ctx.k)]
            target = [M.add(a, b) for a, b in zip(M.matvec(ctx.A_for(i), sh), eh)]
            Tfake.append([M.sub(a, b) for a, b in zip(target, sums[i])]); s_adv.append(sh)
        for j in Sx:
            if j in corrupt: board[(Sx, j)] = (sha3(D_CONTRIB + encS(Sx) + enc_T(Tfake)), Tfake)
        attack["s_adv"] = s_adv
    used = {}
    for S in ctx.subsets:
        if agreement_check:
            digs = {board[(S, j)][0] for j in S}
            if len(digs) != 1:
                blamed = blame(ctx, seeds, board, S)
                raise Abort(f"subset {S}: holders published different contributions -> pool rejected; blamed parties {sorted(blamed)}", blamed)
            j0 = min(S); T = board[(S, j0)][1]
            if sha3(D_CONTRIB + encS(S) + enc_T(T)) != board[(S, j0)][0]: raise Abort(f"subset {S}: data does not match digest")
        else:
            T = board[(S, min(S))][1]
        used[S] = T
    eks = []
    for i in range(ctx.size):
        th = [[0] * 256 for _ in range(ctx.k)]
        for S in ctx.subsets: th = [M.add(a, b) for a, b in zip(th, used[S][i])]
        eks.append(b"".join(M.enc(x, 12) for x in th) + ctx.rho_i(i))
    return Pool(ctx, eks), keys

def blame(ctx, seeds, board, S):
    """Identifiable abort.  A holder j of S that sees a mismatch reveals its subset seed (checked against the public seed hash:
    it cannot lie about it).  Everybody recomputes the contribution and blames every holder whose published digest differs.
    A false complaint is self-defeating: if j's own publication disagrees with the recomputation, j is blamed.  Only the
    pool being aborted is affected (it is discarded); the seed of a subset with no corrupt holder is never revealed because
    no mismatch can arise there."""
    for j in S:
        if sha3(seeds[j][S]) != ctx.seed_hash[S]: continue
        T = [contribution(ctx, S, GGMKey(seeds[j][S]).eval(i), i) for i in range(ctx.size)]
        true = sha3(D_CONTRIB + encS(S) + enc_T(T))
        blamed = {l for l in S if board[(S, l)][0] != true}
        if j not in blamed: return blamed
    return set(S)

# ------------------------------------------------------------------ Merkle (leaf/node prefixes, odd node promoted, index in leaf)
def mleaf(i, ek): return sha3(b"\x00" + u64(i) + ek)
def mnode(l, r): return sha3(b"\x01" + l + r)
def mroot(leaves):
    lv = list(leaves)
    while len(lv) > 1:
        nxt = [mnode(lv[a], lv[a + 1]) for a in range(0, len(lv) - 1, 2)]
        if len(lv) % 2: nxt.append(lv[-1])
        lv = nxt
    return lv[0]
def mpath(leaves, idx):
    lv, path = list(leaves), []
    while len(lv) > 1:
        if idx % 2 == 1: path.append(lv[idx - 1])
        elif idx + 1 < len(lv): path.append(lv[idx + 1])
        nxt = [mnode(lv[a], lv[a + 1]) for a in range(0, len(lv) - 1, 2)]
        if len(lv) % 2: nxt.append(lv[-1])
        lv, idx = nxt, idx // 2
    return path
def mverify(i, ek, count, path, root):
    h, idx, w, it = mleaf(i, ek), i, count, iter(path)
    while w > 1:
        if idx % 2 == 1:
            sib = next(it, None)
            if sib is None: return False
            h = mnode(sib, h)
        elif idx + 1 < w:
            sib = next(it, None)
            if sib is None: return False
            h = mnode(h, sib)
        idx //= 2; w = (w + 1) // 2
    return next(it, None) is None and h == root

class Pool:
    def __init__(s, ctx, eks):
        s.ctx, s.eks = ctx, eks; s.leaves = [mleaf(i, ek) for i, ek in enumerate(eks)]; s.root = mroot(s.leaves)
    def header(s):
        c = s.ctx
        return D_HDR + c.pid + struct.pack(">HBBBI", c.level, c.n, c.t, c.p, len(s.eks)) + c.rho + s.root

# ------------------------------------------------------------------ decryption phase
class Refused(Exception): pass

class Holder:
    """One party.  Answers only authenticated requests, one ciphertext per key index; punctures its key on first answer.
    mode "A": burn state is local.  mode "B": additionally a partial answer is released only against a quorum of signed
    burn receipts (q = ceil((n+t)/2) distinct parties bound index i to the same ciphertext hash), which survives a corrupt
    combiner, a double-signing lessee, and the rollback of a minority of holders."""
    def __init__(s, ctx, idx, keys, lease_pks, require_auth=True, mode="A", sk=None, party_pks=None):
        s.ctx, s.idx, s.keys, s.lease_pks, s.require_auth = ctx, idx, keys, lease_pks, require_auth
        s.mode, s.sk, s.party_pks = mode, sk, party_pks or {}
        s.q = -(-(ctx.n + ctx.t) // 2)
        s.bound, s.cache = {}, {}
    def snapshot(s):
        import copy
        return copy.deepcopy((s.keys, s.bound, s.cache))
    def restore(s, snap):                                      # models a rollback: backup restore, VM snapshot, replay of old disk
        import copy
        s.keys, s.bound, s.cache = copy.deepcopy(snap)
    def _auth(s, i, hc, sig):
        if not s.require_auth: return
        pk = s.lease_pks.get(i)
        if pk is None: raise Refused("index not leased")
        try: pk.verify(sig, D_REQ + s.ctx.pid + u64(i) + hc)
        except InvalidSignature: raise Refused("bad request signature")
    def receipt(s, i, c, sig):
        """Mode B step 1: reserve index i for this ciphertext and sign a burn receipt."""
        hc = sha3(c); s._auth(i, hc, sig)
        if s.bound.get(i, hc) != hc: raise Refused("index already bound to a different ciphertext")
        s.bound[i] = hc
        return (s.idx, s.sk.sign(D_BURN + s.ctx.pid + u64(i) + hc))
    def _check_receipts(s, i, hc, receipts):
        good = set()
        for who, sg in receipts:
            try: s.party_pks[who].verify(sg, D_BURN + s.ctx.pid + u64(i) + hc); good.add(who)
            except (InvalidSignature, KeyError): pass
        if len(good) < s.q: raise Refused(f"need {s.q} burn receipts, have {len(good)}")
    def partial(s, S, i, c, sig, receipts=None):
        ctx = s.ctx; hc = sha3(c); s._auth(i, hc, sig)
        if S not in s.keys: raise Refused("not a holder of this subset")
        if s.mode == "B":
            if s.bound.get(i) != hc: s.receipt(i, c, sig)      # a holder asked directly reserves and signs its own receipt
            s._check_receipts(i, hc, receipts or [])
        if s.bound.get(i, hc) != hc: raise Refused("index already bound to a different ciphertext")
        if (S, i) in s.cache: return s.cache[(S, i)]           # idempotent retry of the same ciphertext
        set_level(ctx.level); u, _ = M.parse_ct(c)
        new = {}
        for S2 in s.keys:                                      # compute everything first (atomic: no half-punctured state)
            sh, _ = comps(ctx, S2, s.keys[S2].eval(i))
            new[S2] = M.intt(M.dotv(sh, [M.ntt(x) for x in u]))
        for S2 in s.keys:                                      # the index is leased as a whole: puncture it in every subset key
            s.keys[S2].puncture(i); s.cache[(S2, i)] = new[S2]
        s.bound[i] = hc
        return s.cache[(S, i)]

def combine(pool, i, c, answers):
    """answers: {S: d_S}.  Returns (K or None, status, w)."""
    ctx = pool.ctx; set_level(ctx.level); ek = pool.eks[i]
    _, v = M.parse_ct(c); w = v
    for S in ctx.subsets:
        if S not in answers: return None, f"missing subset {S}", None
        w = M.sub(w, answers[S])
    m = M.enc(M.compress(w, 1), 1); Kp, rp = M.G(m + M.H(ek))
    ok = M.kpke_encrypt(ek, m, rp) == c                         # FIPS 203 re-encryption check, public data only
    return (Kp if ok else None), ("ok" if ok else "rejected"), w

def request_sig(sk, ctx, i, c): return sk.sign(D_REQ + ctx.pid + u64(i) + sha3(c))

def threshold_decaps(pool, holders, i, c, sk, responders, liar=None, receipts_from=None):
    """receipts_from: list of parties asked for a burn receipt first (mode B)."""
    ctx = pool.ctx; sig = request_sig(sk, ctx, i, c) if sk else b""; answers = {}
    rc = None
    if receipts_from is not None:
        rc = []
        for j in receipts_from:
            try: rc.append(holders[j].receipt(i, c, sig))
            except Refused: pass
    for S in ctx.subsets:
        j = next((r for r in responders if r in S), None)
        if j is None: continue
        d = holders[j].partial(S, i, c, sig, rc) if rc is not None else holders[j].partial(S, i, c, sig)
        if liar == j: d = [(x + 777) % Q for x in d]
        answers[S] = d
    return combine(pool, i, c, answers)

def make_holders(ctx, keys, lease_pks, require_auth=True, mode="A"):
    sks = {l: mldsa.MLDSA44PrivateKey.generate() for l in keys}; pks = {l: sks[l].public_key() for l in keys}
    return {l: Holder(ctx, l, keys[l], lease_pks, require_auth, mode, sks[l], pks) for l in keys}

def lib_encaps(ctx, ek):
    return ctx.L["lib_pub"].from_public_bytes(ek).encapsulate()          # unmodified third-party FIPS 203 sender
