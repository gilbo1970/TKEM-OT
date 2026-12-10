"""
Step 1: is a pool of one-time THRESHOLD keys compatible with standard ML-KEM (FIPS 203) senders?

Parts
  A. A from-scratch FIPS 203 ML-KEM-768 (K-PKE + FO), cross-checked against the `cryptography`
     library (OpenSSL/Rust backend): same seed -> same public key; encaps/decaps interoperate both ways.
  B. Threshold one-time keys: for each subset S of size n-t+1 a seed k_S (replicated / PRSS).
     Key #i: s = sum_S s_S, e = sum_S e_S, each component drawn from SHAKE256(k_S, i, ...).
     t_hat = A_hat*s_hat + e_hat assembled from per-subset contributions; ek_i = Encode12(t_hat) || rho
     -> a byte-exact ML-KEM-768 encapsulation key. Pool committed by one Merkle root.
  C. Sender = cryptography's MLKEM768PublicKey.encapsulate() (unmodified, third-party).
  D. Threshold decapsulation: each subset holder returns NTT^-1(s_hat_S^T * NTT(u)) (one round).
     Combiner: w = v - sum, m = Compress1(w), (K, r) = G(m || H(ek)), RE-ENCRYPT with the public ek
     and compare with the ciphertext (the FIPS 203 FO check, done with public data only).
  E. Tests: correctness vs the library's K, t-1 parties, a lying party, a tampered ciphertext,
     replay of a burned index, noise / failure rate, coalition security, timing, sizes.
"""
import hashlib, os, itertools, math, time, json, statistics
from cryptography.hazmat.primitives.asymmetric import mlkem
import tkem as K   # for the lattice estimator (primal uSVP, core-SVP)

Q, N, KK, ETA1, ETA2, DU, DV = 3329, 256, 3, 2, 2, 10, 4

# ---------------- FIPS 203 primitives ----------------
def bitrev7(x): return int(f"{x:07b}"[::-1], 2)
ZETAS = [pow(17, bitrev7(i), Q) for i in range(128)]
GAMMAS = [pow(17, 2 * bitrev7(i) + 1, Q) for i in range(128)]

def ntt(f):
    f = list(f); i = 1; ln = 128
    while ln >= 2:
        for st in range(0, 256, 2 * ln):
            z = ZETAS[i]; i += 1
            for j in range(st, st + ln):
                t = z * f[j + ln] % Q; f[j + ln] = (f[j] - t) % Q; f[j] = (f[j] + t) % Q
        ln //= 2
    return f

def intt(f):
    f = list(f); i = 127; ln = 2
    while ln <= 128:
        for st in range(0, 256, 2 * ln):
            z = ZETAS[i]; i -= 1
            for j in range(st, st + ln):
                t = f[j]; f[j] = (t + f[j + ln]) % Q; f[j + ln] = z * (f[j + ln] - t) % Q
        ln *= 2
    return [x * 3303 % Q for x in f]

def mul_ntt(a, b):
    c = [0] * 256
    for i in range(128):
        a0, a1, b0, b1, g = a[2 * i], a[2 * i + 1], b[2 * i], b[2 * i + 1], GAMMAS[i]
        c[2 * i] = (a0 * b0 + a1 * b1 * g) % Q; c[2 * i + 1] = (a0 * b1 + a1 * b0) % Q
    return c

def add(a, b): return [(x + y) % Q for x, y in zip(a, b)]
def sub(a, b): return [(x - y) % Q for x, y in zip(a, b)]

def bytes_to_bits(B): return [(byte >> j) & 1 for byte in B for j in range(8)]
def bits_to_bytes(b): return bytes(sum(b[8 * i + j] << j for j in range(8)) for i in range(len(b) // 8))

def enc(F, d):
    b = []
    for a in F:
        for j in range(d): b.append((a >> j) & 1)
    return bits_to_bytes(b)

def dec(B, d):
    b = bytes_to_bits(B); m = Q if d == 12 else (1 << d)
    return [sum(b[i * d + j] << j for j in range(d)) % m for i in range(256)]

def compress(x, d): return [((v << d) + Q // 2) // Q % (1 << d) for v in x]
def decompress(y, d): return [(v * Q + (1 << (d - 1))) >> d for v in y]

def G(x): h = hashlib.sha3_512(x).digest(); return h[:32], h[32:]
def H(x): return hashlib.sha3_256(x).digest()
def J(x): return hashlib.shake_256(x).digest(32)
def PRF(eta, s, b): return hashlib.shake_256(s + bytes([b])).digest(64 * eta)

def sample_ntt(B):
    out = []; buf = hashlib.shake_128(B).digest(1344); pos = 0
    while len(out) < 256:
        if pos + 3 > len(buf): buf = hashlib.shake_128(B).digest(len(buf) * 2)
        c0, c1, c2 = buf[pos], buf[pos + 1], buf[pos + 2]; pos += 3
        d1 = c0 + 256 * (c1 % 16); d2 = c1 // 16 + 16 * c2
        if d1 < Q: out.append(d1)
        if d2 < Q and len(out) < 256: out.append(d2)
    return out

def cbd(B, eta):
    b = bytes_to_bits(B)
    return [(sum(b[2 * i * eta + j] for j in range(eta)) - sum(b[2 * i * eta + eta + j] for j in range(eta))) % Q for i in range(256)]

def gen_A(rho): return [[sample_ntt(rho + bytes([j, i])) for j in range(KK)] for i in range(KK)]

def matvec(A, v, transpose=False):
    out = []
    for i in range(KK):
        acc = [0] * 256
        for j in range(KK): acc = add(acc, mul_ntt(A[j][i] if transpose else A[i][j], v[j]))
        out.append(acc)
    return out

def dotv(a, b):
    acc = [0] * 256
    for x, y in zip(a, b): acc = add(acc, mul_ntt(x, y))
    return acc

# ---------------- K-PKE / ML-KEM (FIPS 203, Alg. 13-18) ----------------
def kpke_keygen(d):
    rho, sigma = G(d + bytes([KK])); A = gen_A(rho); Nc = 0; s = []; e = []
    for _ in range(KK): s.append(cbd(PRF(ETA1, sigma, Nc), ETA1)); Nc += 1
    for _ in range(KK): e.append(cbd(PRF(ETA1, sigma, Nc), ETA1)); Nc += 1
    sh = [ntt(x) for x in s]; eh = [ntt(x) for x in e]
    th = [add(x, y) for x, y in zip(matvec(A, sh), eh)]
    return b"".join(enc(x, 12) for x in th) + rho, b"".join(enc(x, 12) for x in sh)

def kpke_encrypt(ek, m, r):
    th = [dec(ek[384 * i:384 * (i + 1)], 12) for i in range(KK)]; rho = ek[384 * KK:]
    A = gen_A(rho); Nc = 0; y = []; e1 = []
    for _ in range(KK): y.append(cbd(PRF(ETA1, r, Nc), ETA1)); Nc += 1
    for _ in range(KK): e1.append(cbd(PRF(ETA2, r, Nc), ETA2)); Nc += 1
    e2 = cbd(PRF(ETA2, r, Nc), ETA2); yh = [ntt(x) for x in y]
    u = [add(intt(x), z) for x, z in zip(matvec(A, yh, transpose=True), e1)]
    mu = decompress(dec(m, 1), 1)
    v = add(add(intt(dotv(th, yh)), e2), mu)
    return b"".join(enc(compress(x, DU), DU) for x in u) + enc(compress(v, DV), DV)

def parse_ct(c):
    u = [decompress(dec(c[32 * DU * i:32 * DU * (i + 1)], DU), DU) for i in range(KK)]
    v = decompress(dec(c[32 * DU * KK:], DV), DV)
    return u, v

def kpke_decrypt(dk, c):
    u, v = parse_ct(c); sh = [dec(dk[384 * i:384 * (i + 1)], 12) for i in range(KK)]
    w = sub(v, intt(dotv(sh, [ntt(x) for x in u])))
    return enc(compress(w, 1), 1)

def keygen_internal(d, z):
    ek, dkp = kpke_keygen(d); return ek, dkp + ek + H(ek) + z

def encaps_internal(ek, m):
    Kk, r = G(m + H(ek)); return Kk, kpke_encrypt(ek, m, r)

def decaps(dk, c):
    dkp, ek, h, z = dk[:384 * KK], dk[384 * KK:768 * KK + 32], dk[768 * KK + 32:768 * KK + 64], dk[768 * KK + 64:]
    m = kpke_decrypt(dkp, c); Kp, rp = G(m + h)
    return Kp if kpke_encrypt(ek, m, rp) == c else J(z + c)

# ---------------- threshold one-time key pool ----------------
def comp_sample(seed, idx, tag, j, dist):
    B = hashlib.shake_256(seed + idx.to_bytes(8, "big") + tag + bytes([j])).digest(256)
    if dist == "cbd1": return cbd(B[:64], 1)
    p = dist                                      # sparse ternary: P(+1)=P(-1)=p/256
    return [1 if x < p else (Q - 1 if x < 2 * p else 0) for x in B]

class Pool:
    def __init__(s, n, t, dist, size):
        s.n, s.t, s.dist, s.size = n, t, dist, size
        s.subsets = list(itertools.combinations(range(1, n + 1), n - t + 1))
        s.seeds = {S: os.urandom(32) for S in s.subsets}
        s.rho = os.urandom(32); s.A = gen_A(s.rho); s.burned = set()
        s.eks = [s._ek(i) for i in range(size)]
        s.leaves = [H(ek) for ek in s.eks]; s.root = merkle_root(s.leaves)
    def comp(s, S, i):
        sh = [ntt(comp_sample(s.seeds[S], i, b"s", j, s.dist)) for j in range(KK)]
        eh = [ntt(comp_sample(s.seeds[S], i, b"e", j, s.dist)) for j in range(KK)]
        return sh, eh
    def _ek(s, i):                                # each subset holder contributes A*s_S + e_S
        th = [[0] * 256 for _ in range(KK)]
        for S in s.subsets:
            sh, eh = s.comp(S, i)
            th = [add(a, add(b, c)) for a, b, c in zip(th, matvec(s.A, sh), eh)]
        return b"".join(enc(x, 12) for x in th) + s.rho
    def partial(s, S, i, c, lie=False):           # what the holder of subset S sends back
        u, _ = parse_ct(c); sh, _ = s.comp(S, i)
        p = intt(dotv(sh, [ntt(x) for x in u]))
        if lie: p = [(x + 777) % Q for x in p]
        return p
    def decaps(s, i, c, responders, liar=None, burn=True):
        if burn and i in s.burned: return None, "burned"
        ek = s.eks[i]; _, v = parse_ct(c); w = v
        for S in s.subsets:
            holder = next((r for r in responders if r in S), None)
            if holder is None: continue
            w = sub(w, s.partial(S, i, c, lie=(holder == liar)))
        m = enc(compress(w, 1), 1); Kp, rp = G(m + H(ek))
        ok = kpke_encrypt(ek, m, rp) == c          # FO re-encryption check, public data only
        if ok and burn: s.burned.add(i)
        return (Kp if ok else None), ("ok" if ok else "rejected")
    def full_s(s, i):
        acc = [[0] * 256 for _ in range(KK)]
        for S in s.subsets: acc = [add(a, b) for a, b in zip(acc, s.comp(S, i)[0])]
        return acc

def merkle_root(leaves):
    lv = list(leaves)
    while len(lv) > 1:
        if len(lv) % 2: lv.append(lv[-1])
        lv = [H(lv[k] + lv[k + 1]) for k in range(0, len(lv), 2)]
    return lv[0]

def merkle_path(leaves, idx):
    lv = list(leaves); path = []
    while len(lv) > 1:
        if len(lv) % 2: lv.append(lv[-1])
        path.append((lv[idx ^ 1], idx % 2)); lv = [H(lv[k] + lv[k + 1]) for k in range(0, len(lv), 2)]; idx //= 2
    return path

def merkle_verify(leaf, path, root):
    h = leaf
    for sib, right in path: h = H(sib + h) if right else H(h + sib)
    return h == root

def centered(x): return x - Q if x > Q // 2 else x

# ---------------- experiments ----------------
def part_A(trials=10):
    ok_pk = ok_enc = ok_dec = 0
    for _ in range(trials):
        sk = mlkem.MLKEM768PrivateKey.generate(); seed = sk.private_bytes_raw(); pk = sk.public_key().public_bytes_raw()
        ek, dk = keygen_internal(seed[:32], seed[32:]); ok_pk += ek == pk
        Klib, c = sk.public_key().encapsulate(); ok_dec += decaps(dk, c) == Klib
        Km, c2 = encaps_internal(ek, os.urandom(32)); ok_enc += sk.decapsulate(c2) == Km
    return dict(trials=trials, same_public_key=ok_pk, my_decaps_of_lib_ciphertext=ok_dec, lib_decaps_of_my_ciphertext=ok_enc)

def run_config(n, t, dist, keys=120):
    P = Pool(n, t, dist, keys); T = list(range(1, t + 1))
    match = 0; noise = []; tpart = []; tcomb = []
    for i in range(keys):
        path = merkle_path(P.leaves, i); assert merkle_verify(H(P.eks[i]), path, P.root)
        pub = mlkem.MLKEM768PublicKey.from_public_bytes(P.eks[i])     # library parses our key
        Klib, c = pub.encapsulate()                                     # unmodified FIPS 203 sender
        t0 = time.perf_counter(); u, v = parse_ct(c); parts = []
        for S in P.subsets:
            parts.append(P.partial(S, i, c))
        t1 = time.perf_counter()
        Kp, st = P.decaps(i, c, T)
        t2 = time.perf_counter()
        tpart.append((t1 - t0) / len(P.subsets)); tcomb.append(t2 - t1 - (t1 - t0))
        match += (Kp == Klib)
        # noise of this decryption (god view): w - round(q/2)*m
        sh = P.full_s(i); w = sub(v, intt(dotv(sh, [ntt(x) for x in u])))
        m_bits = dec(enc(compress(w, 1), 1), 1)
        noise += [centered((wv - (Q + 1) // 2 * b) % Q) for wv, b in zip(w, m_bits)]
    sd = statistics.pstdev(noise)
    from scipy.stats import norm
    pf = 256 * 2 * norm.sf((Q // 4) / sd)
    # adversarial tests on fresh indices
    extra = Pool(n, t, dist, 6); res = {}
    pub = lambda i: mlkem.MLKEM768PublicKey.from_public_bytes(extra.eks[i])
    K0, c0 = pub(0).encapsulate(); res["t_minus_1_parties"] = extra.decaps(0, c0, list(range(1, t)))[1]
    K1, c1 = pub(1).encapsulate()
    liar = 1
    r1 = extra.decaps(1, c1, list(range(1, t + 1)), liar=liar)[1]
    others = [p for p in range(1, n + 1) if p != liar][:t]
    Kr, r2 = extra.decaps(1, c1, others)
    res["lying_party"] = f"{r1}; retry without party {liar}: {r2}, key matches={Kr == K1}"
    K2, c2 = pub(2).encapsulate(); bad = bytearray(c2); bad[-1] ^= 0x10
    res["tampered_ciphertext"] = extra.decaps(2, bytes(bad), list(range(1, t + 1)))[1]
    K3, c3 = pub(3).encapsulate(); extra.decaps(3, c3, list(range(1, t + 1)))
    K3b, c3b = pub(3).encapsulate(); res["second_use_of_index"] = extra.decaps(3, c3b, list(range(1, t + 1)))[1]
    var_c = 0.5 if dist == "cbd1" else 2 * dist / 256
    sec_coal = K.primal_bits(768, Q, math.sqrt(var_c))
    sec_full = K.primal_bits(768, Q, math.sqrt(var_c * len(P.subsets)))
    return dict(n=n, t=t, subsets=len(P.subsets), component=("CBD eta=1" if dist == "cbd1" else f"ternary p={dist}/256"),
                var_component=round(var_c, 3), var_total=round(var_c * len(P.subsets), 2),
                keys=keys, K_matches_library=match, noise_std=round(sd, 1), noise_max=max(abs(x) for x in noise),
                fail_log2=round(math.log2(pf), 1), sec_bits_coalition_t_minus_1=round(sec_coal, 1),
                sec_bits_outsider=round(sec_full, 1), ms_partial_per_subset=round(1000 * statistics.mean(tpart), 1),
                ms_combine_incl_reencrypt=round(1000 * statistics.mean(tcomb), 1), merkle_path_bytes=32 * math.ceil(math.log2(keys)),
                **res)

if __name__ == "__main__":
    out = {"A_fips203_crosscheck": part_A(10)}
    print("A:", out["A_fips203_crosscheck"])
    out["ref_mlkem768_bits"] = round(K.primal_bits(768, Q, 1.0), 1)
    out["ref_mlkem512_bits"] = round(K.primal_bits(512, Q, math.sqrt(1.5)), 1)
    print("reference estimator: ML-KEM-768", out["ref_mlkem768_bits"], " ML-KEM-512", out["ref_mlkem512_bits"])
    out["configs"] = []
    for cfg in [(5, 3, "cbd1"), (5, 3, 13), (3, 2, "cbd1"), (4, 3, "cbd1")]:
        r = run_config(*cfg); out["configs"].append(r); print(json.dumps(r, ensure_ascii=False))
    out["sizes"] = dict(ek=1184, ct=1088, merkle_path_2_20=640)
    json.dump(out, open("mlkem_threshold_results.json", "w"), indent=1, ensure_ascii=False)
