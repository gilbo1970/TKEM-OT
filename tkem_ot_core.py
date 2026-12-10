"""
TKEM-OT Core: ideal (trusted) dealer, genuine FIPS 203 KeyGen, Shamir sharing of s_hat over Z_q, exact linear threshold decryption.
No distributed key generation, no noise budget: the key is an ordinary ML-KEM-1024 key whose decapsulation key s is Shamir-shared.
"""
import os, itertools
from cryptography.hazmat.primitives.asymmetric import mlkem
import mlkem_threshold as M, tkem_ref as T, shamir_setup as S

def core_keygen(level, t, n, seed=None):
    L = T.set_level(level); seed = seed or os.urandom(64); d, z = seed[:32], seed[32:]
    ek, dk = M.keygen_internal(d, z); k = L["k"]
    s_hat = [M.dec(dk[384 * i:384 * (i + 1)], 12) for i in range(k)]
    ids = list(range(1, n + 1)); shares = S.share_polys(s_hat, t, ids)
    lib = {1024: mlkem.MLKEM1024PrivateKey, 768: mlkem.MLKEM768PrivateKey}[level].from_seed_bytes(seed)
    return dict(level=level, t=t, n=n, ids=ids, ek=ek, shares=shares, s_hat=s_hat, dk=dk, lib=lib, seed=seed)

def partial(key, l, c):
    T.set_level(key["level"]); u, v = M.parse_ct(c); un = [M.ntt(x) for x in u]
    return M.intt(M.dotv(key["shares"][l], un))

def combine(key, c, responders, partials):
    T.set_level(key["level"]); u, v = M.parse_ct(c); lam = S.lagrange_at(list(responders), 0); w = v
    for L_, l in zip(lam, responders): w = M.sub(w, [x * L_ % M.Q for x in partials[l]])
    return w

def decaps(key, c, responders):
    partials = {l: partial(key, l, c) for l in responders}; w = combine(key, c, responders, partials)
    m = M.enc(M.compress(w, 1), 1); Kp, rp = M.G(m + M.H(key["ek"]))
    return Kp if M.kpke_encrypt(key["ek"], m, rp) == c else None
