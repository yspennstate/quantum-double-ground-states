"""Finite checks of the lemmas of the paper for G = S3.

Part A: a small disk with a collar (centre v*, two boundary vertices, two faces, two flaps).
Part B: the square lattice (charge conservation and commutation with the constraints).
"""
import itertools
import random

import numpy as np

perms = list(itertools.permutations(range(3)))
idx = {p: i for i, p in enumerate(perms)}
n = 6
MUL = np.array([[idx[tuple(a[b[i]] for i in range(3))] for b in perms] for a in perms], dtype=np.int8)
INV = np.array([idx[tuple(sorted(range(3), key=lambda i: p[i]))] for p in perms], dtype=np.int8)
E = idx[(0, 1, 2)]


def m(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = int(MUL[out, x])
    return out


def inv(a):
    return int(INV[a])


def conj(k, a):  # k a k^-1
    return m(k, a, inv(k))


def order(a):
    k, x = 1, a
    while x != E:
        x, k = m(x, a), k + 1
    return k


def centralizer(c):
    return [k for k in range(n) if m(k, c) == m(c, k)]


classes = []
for a in range(n):
    cl = sorted({conj(k, a) for k in range(n)})
    if cl not in classes:
        classes.append(cl)
classes.sort(key=len)  # identity, then 3-cycles (2), then transpositions (3)


def irreps(c):
    """characters of the centralizer of c as dicts, with names and dimensions"""
    N = centralizer(c)
    if len(N) == 6:
        sign = {k: (-1 if order(k) == 2 else 1) for k in N}
        std = {k: sum(perms[k][i] == i for i in range(3)) - 1 for k in N}
        return [("triv", 1, {k: 1 for k in N}), ("sign", 1, sign), ("std", 2, std)]
    g = [k for k in N if order(k) == len(N)][0]
    powers = [E]
    for _ in range(len(N) - 1):
        powers.append(m(powers[-1], g))
    w = np.exp(2j * np.pi / len(N))
    return [("triv" if j == 0 else "chi%d" % j, 1, {powers[t]: w ** (j * t) for t in range(len(N))})
            for j in range(len(N))]


SECTORS = []
for cl in classes:
    c = cl[0]
    s = {}
    for h in cl:
        s[h] = [k for k in range(n) if conj(k, c) == h][0]
    for name, dim, chi in irreps(c):
        SECTORS.append(dict(C=cl, c=c, s=s, name=name, dim=dim, chi=chi,
                            E=int(cl != [E]) + int(name != "triv"), d=len(cl) * dim))

# ---------------- part A: the small disk ----------------
# vertices 0=v*, 1=a, 2=b, 3=a_out, 4=b_out
EDGES = [(0, 1), (0, 2), (1, 2), (2, 1), (1, 3), (2, 4), (3, 4), (4, 3)]
SA, SB, E1, E2, RA, RB, D1, D2 = range(8)
LAM, DEL = [SA, SB, E1, E2], [RA, RB, D1, D2]
FACES = {"f1": [(SA, 1), (E1, 1), (SB, -1)], "f2": [(SB, 1), (E2, 1), (SA, -1)],
         "F1": [(E1, 1), (RB, 1), (D1, -1), (RA, -1)], "F2": [(E2, 1), (RA, 1), (D2, -1), (RB, -1)]}
FN = ["f1", "f2", "F1", "F2"]
VN = [0, 1, 2]
NC = n ** 8
ND = n ** 4

cfg = np.indices((n,) * 8, dtype=np.int8).reshape(8, NC)  # edge 0 is the slowest index


def gauge(c, g):
    out = np.empty_like(c)
    for e, (s, t) in enumerate(EDGES):
        out[e] = MUL[MUL[g.get(s, E), c[e]], INV[g.get(t, E)]]
    return out


def index(c, edges):
    k = np.zeros(c.shape[1], dtype=np.int64)
    for e in edges:
        k = k * n + c[e]
    return k


def hol(c, word):
    out = np.full(c.shape[1], E, dtype=np.int8)
    for e, o in word:
        out = MUL[out, c[e] if o == 1 else INV[c[e]]]
    return out


flat = {f: hol(cfg, FACES[f]) == E for f in FN}
facebits = sum(flat[f].astype(np.int64) << i for i, f in enumerate(FN))
lam_i = index(cfg, LAM)
del_i = index(cfg, DEL)

# collar data on Delta alone
dl = np.indices((n,) * 4, dtype=np.int8).reshape(4, ND)
ra, rb, d1, d2 = dl
e1d = MUL[MUL[ra, d1], INV[rb]]
e2d = MUL[MUL[rb, d2], INV[ra]]
hd = MUL[e1d, e2d]


def didx(a, b, c, d):
    return ((a.astype(np.int64) * n + b) * n + c) * n + d


def gamma_perm(k):
    g1 = MUL[MUL[INV[e1d], k], e1d]
    return didx(MUL[k, ra], MUL[g1, rb], d1, d2)


gp = [gamma_perm(k) for k in range(n)]
for k in range(n):
    for l in range(n):
        assert np.array_equal(gp[k][gp[l]], gp[m(k, l)])
    assert np.array_equal(hd[gp[k]], np.array([conj(k, int(h)) for h in hd]))


def charge(sec):
    Q = np.zeros((ND, ND), dtype=complex)
    for h in sec["C"]:
        cols = np.nonzero(hd == h)[0]
        for k in centralizer(h):
            kk = m(inv(sec["s"][h]), k, sec["s"][h])
            coef = sec["dim"] / len(centralizer(h)) * np.conj(sec["chi"][kk])
            np.add.at(Q, (gp[k][cols], cols), coef)
    return Q


QS = [charge(s) for s in SECTORS]
assert np.allclose(sum(QS), np.eye(ND))
for Q in QS:
    assert np.allclose(Q @ Q, Q) and np.allclose(Q, Q.conj().T) and np.trace(Q).real > 0.5
    # collar part of every vertex gauge transformation (boundary and outer vertices)
    for v in (1, 2, 3, 4):
        for a in range(n):
            r_a, r_b, x1, x2 = ra, rb, d1, d2
            if v == 1:
                r_a = MUL[a, ra]
            if v == 2:
                r_b = MUL[a, rb]
            if v == 3:
                r_a, x1, x2 = MUL[ra, INV[a]], MUL[a, d1], MUL[d2, INV[a]]
            if v == 4:
                r_b, x1, x2 = MUL[rb, INV[a]], MUL[d1, INV[a]], MUL[a, d2]
            p = didx(r_a, r_b, x1, x2)
            assert np.allclose(Q[np.ix_(p, p)], Q), (v, a)
    # flap constraints: Q keeps the collar boundary values
    rows, cols = np.nonzero(np.abs(Q) > 1e-12)
    assert np.array_equal(e1d[rows], e1d[cols]) and np.array_equal(e2d[rows], e2d[cols])
print("A1: gamma is a representation, the 8 charges are projections summing to 1, commute with all terms")

# traces of products of constraints with Q, and the partial traces rho_S
subsets = [(vs, fm) for vs in range(8) for fm in range(16)]
tr = np.zeros((8, 16, len(SECTORS)), dtype=complex)
SS = {"empty": (0b111, 0b1111), "f*": (0b111, 0b1110), "v*": (0b110, 0b1111), "v*f*": (0b110, 0b1110)}
rho = {k: np.zeros((ND, ND)) for k in SS}
deltas = np.arange(ND)
for g in itertools.product(range(n), repeat=3):
    gd = {v: g[v] for v in VN}
    img = gauge(cfg, gd)
    stable = index(img, LAM) == lam_i
    img_d = np.zeros(ND, dtype=np.int64)
    img_d[del_i[stable]] = index(img, DEL)[stable]  # the collar image depends only on delta when lambda is fixed
    cnt = np.bincount(del_i[stable] * 16 + facebits[stable], minlength=ND * 16).reshape(ND, 16)
    ra2, rb2 = MUL[g[1], ra], MUL[g[2], rb]
    full_img = didx(ra2, rb2, d1, d2)
    assert np.array_equal(img_d[cnt.sum(1) > 0], full_img[cnt.sum(1) > 0])
    qv = np.array([Q[deltas, full_img] for Q in QS])  # Q[delta, g.delta]
    supp = sum(1 << v for v in VN if g[v] != E)
    for fm in range(16):
        have = [b for b in range(16) if b & fm == fm]
        c = cnt[:, have].sum(1)
        val = qv @ c
        for vs in range(8):
            if supp & ~vs == 0:
                tr[vs, fm] += val / n ** bin(vs).count("1")
        for name, (svs, sfm) in SS.items():
            if sfm == fm and supp & ~svs == 0:
                np.add.at(rho[name], (full_img, deltas), c / n ** bin(svs).count("1"))

FULL = 0b1111111  # bits 0..2 vertices, bits 3..6 faces


def trace_of(mask, q):
    return tr[mask & 7, mask >> 3, q]


print("A2: smallest number of violated constraints carried by each charge (E_Q predicted)")
for q, sec in enumerate(SECTORS):
    weight = {}
    for s in range(128):
        val, u = 0, s
        while True:
            val += (-1) ** bin(u).count("1") * trace_of((FULL & ~s) | u, q)
            if u == 0:
                break
            u = (u - 1) & s
        weight[s] = val.real
    assert min(weight.values()) > -1e-6
    low = min(bin(s).count("1") for s, w in weight.items() if w > 1e-6)
    print("   |C|=%d %-5s  measured %d  predicted %d" % (len(sec["C"]), sec["name"], low, sec["E"]))
    assert low == sec["E"]

print("A3: smallest eigenvalue of rho_S on the range of each charge (positive where Lemma 5.1 says)")
for name, M in rho.items():
    line = []
    for q, sec in enumerate(SECTORS):
        w, v = np.linalg.eigh(QS[q])
        basis = v[:, w > 0.5]
        low = np.linalg.eigvalsh(basis.conj().T @ M @ basis)[0]
        claimed = {"empty": sec["E"] == 0, "f*": sec["name"] == "triv", "v*": sec["C"] == [E], "v*f*": True}[name]
        if claimed:
            assert low > 1e-9, (name, q, low)
        line.append("%.3g%s" % (max(low, 0) if low > 1e-9 else 0, "*" if claimed else ""))
    print("   S=%-6s %s" % (name, "  ".join(line)))

# ---- Lemma 7.1: the site ----
flat_site = flat["f2"] & flat["F1"] & flat["F2"]
sup = np.nonzero(flat_site)[0]
c = cfg[:, sup]
h = hol(c, FACES["f1"])
y1 = MUL[c[SA], c[RA]]
y2 = MUL[c[SB], c[RB]]
key = (h.astype(np.int64) * n + y1) * n + y2
orbit = np.bincount(key, minlength=216)
assert np.all(orbit == n ** 2) and len(sup) == 216 * 36
pos = -np.ones(NC, dtype=np.int64)
pos[sup] = key
rng = np.random.default_rng(1)
X = rng.normal(size=(36, 36)) + 1j * rng.normal(size=(36, 36))  # any operator on the two spoke edges
M = np.zeros((216, 216), dtype=complex)
sa, sb = c[SA].astype(np.int64), c[SB].astype(np.int64)
rest = sup - (sa * n ** 7 + sb * n ** 6)
for a2 in range(n):
    for b2 in range(n):
        tgt = pos[rest + a2 * n ** 7 + b2 * n ** 6]
        ok = tgt >= 0
        np.add.at(M, (tgt[ok], key[ok]), X[a2 * n + b2, (sa * n + sb)[ok]] / 36.0)


def K(h_, y1_, y2_):
    return (h_ * n + y1_) * n + y2_


model = np.zeros_like(M)
for a in range(n):
    for h_ in range(n):
        vals = [M[K(conj(a, h_), m(a, u), m(a, w)), K(h_, u, w)] for u in range(n) for w in range(n)]
        assert np.allclose(vals, vals[0])
        for u in range(n):
            for w in range(n):
                model[K(conj(a, h_), m(a, u), m(a, w)), K(h_, u, w)] = vals[0]
assert np.allclose(model, M) and np.abs(M).max() > 1e-3
print("A4: Pi' X Pi' is a combination of the site operators, independent of the outer data")

# charge on the orbit basis, and the D(G) module it cuts out
basis_vec = []
for q, sec in enumerate(SECTORS):
    Qs = np.zeros((216, 216), dtype=complex)
    for h_ in sec["C"]:
        for a in centralizer(h_):
            coef = sec["dim"] / len(centralizer(h_)) * np.conj(sec["chi"][m(inv(sec["s"][h_]), a, sec["s"][h_])])
            for u in range(n):
                for w in range(n):
                    Qs[K(h_, m(a, u), m(a, w)), K(h_, u, w)] += coef
    # compare with the charge built from the collar action
    QD = QS[q]
    cd = didx(c[RA], c[RB], c[D1], c[D2])
    lm = index(c, LAM)
    check = np.zeros((216, 216), dtype=complex)
    look = -np.ones((n ** 4, ND), dtype=np.int64)
    look[lm, cd] = key
    for col_d in range(ND):
        rows = np.nonzero(np.abs(QD[:, col_d]) > 1e-12)[0]
        sel = cd == col_d
        for r_d in rows:
            tg = look[lm[sel], r_d]
            assert np.all(tg >= 0)
            np.add.at(check, (tg, key[sel]), QD[r_d, col_d] / 36.0)
    assert np.allclose(check, Qs)
    char = np.zeros((n, n), dtype=complex)
    ops = {}
    for a in range(n):
        A = np.zeros((216, 216))
        for h_ in range(n):
            for u in range(n):
                for w in range(n):
                    A[K(conj(a, h_), m(a, u), m(a, w)), K(h_, u, w)] = 1
        ops[a] = A
        assert np.allclose(A @ Qs, Qs @ A)
        P = A @ Qs
        for h_ in range(n):
            char[a, h_] = sum(P[K(h_, u, w), K(h_, u, w)] for u in range(n) for w in range(n))
    norm = (np.abs(char) ** 2).sum() / n
    dim = np.trace(Qs).real
    mult = dim / sec["d"]
    assert abs(norm - mult ** 2) < 1e-6, (q, norm, mult)
    Av = sum(ops.values()) / n
    B1 = np.diag([1.0 if (k // 36) == E else 0.0 for k in range(216)])
    N = (np.eye(216) - Av) + (np.eye(216) - B1)
    w_, v_ = np.linalg.eigh(Qs)
    bq = v_[:, w_ > 0.5]
    ev = np.linalg.eigvalsh(bq.conj().T @ N @ bq)
    ground = int(np.sum(np.abs(ev - sec["E"]) < 1e-8))
    expected = mult * (sec["d"] if sec["name"] != "triv" else 1)
    assert abs(ev[0] - sec["E"]) < 1e-8 and ground == round(expected), (q, ev[:3], ground, expected)
print("A5: each charge is a multiple of one irreducible D(G) module of dimension d_Q; ground multiplicities agree")


# ---------------- part B: the square lattice ----------------
def lattice(L):
    V = [(x, y) for x in range(-L, L + 1) for y in range(-L, L + 1)]
    loop = ([(x, -L) for x in range(-L, L)] + [(L, y) for y in range(-L, L)]
            + [(x, L) for x in range(L, -L, -1)] + [(-L, y) for y in range(L, -L, -1)])
    return V, loop


def edge(u, v):
    """canonical edge (tail, head) and whether u->v agrees with it"""
    return ((u, v), 1) if u < v else ((v, u), -1)


def get(c, u, v):
    e, o = edge(u, v)
    return c[e] if o == 1 else inv(c[e])


def put(c, u, v, val):
    e, o = edge(u, v)
    c[e] = val if o == 1 else inv(val)


def out_dirs(v, L):
    x, y = v
    return [d for d, ok in (((1, 0), x == L), ((-1, 0), x == -L), ((0, 1), y == L), ((0, -1), y == -L)) if ok]


def add(v, d):
    return (v[0] + d[0], v[1] + d[1])


def normal(u, v, L):
    if u[0] == v[0]:
        return (1, 0) if u[0] == L else (-1, 0)
    return (0, 1) if u[1] == L else (0, -1)


def collar(c, L):
    """vertex list of the loop and the transports tau_i computed from the flaps, and h"""
    _, loop = lattice(L)
    tau = [E]
    for i, u in enumerate(loop):
        v = loop[(i + 1) % len(loop)]
        d = normal(u, v, L)
        e = m(get(c, u, add(u, d)), get(c, add(u, d), add(v, d)), get(c, add(v, d), v))
        tau.append(m(tau[-1], e))
    return loop, tau[:-1], tau[-1]


def gamma(c, L, k):
    loop, tau, _ = collar(c, L)
    out = dict(c)
    for i, v in enumerate(loop):
        g = m(inv(tau[i]), k, tau[i])
        for d in out_dirs(v, L):
            put(out, v, add(v, d), m(g, get(c, v, add(v, d))))
    return out


def all_edges(R):
    es = []
    for x in range(-R, R + 1):
        for y in range(-R, R + 1):
            if x < R:
                es.append(((x, y), (x + 1, y)))
            if y < R:
                es.append(((x, y), (x, y + 1)))
    return es


def face_hol(c, x, y):
    p = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]
    return m(*[get(c, p[i], p[(i + 1) % 4]) for i in range(4)])


random.seed(2)
R = 5
faces = [(x, y) for x in range(-R, R) for y in range(-R, R)]
for trial in range(300):
    L = random.choice([1, 2])
    c = {e: random.randrange(n) for e in all_edges(R)}
    if trial % 3 == 0:  # force many flat faces so the test is not vacuous
        u = {(x, y): random.randrange(n) for x in range(-R, R + 1) for y in range(-R, R + 1)}
        c = {(s, t): m(inv(u[s]), u[t]) for (s, t) in all_edges(R)}
        for e in random.sample(all_edges(R), 3):
            c[e] = random.randrange(n)
    _, _, h = collar(c, L)
    for k in centralizer(h):
        d = gamma(c, L, k)
        assert collar(d, L)[2] == h
        for f in faces:
            assert (face_hol(c, *f) == E) == (face_hol(d, *f) == E), (L, f)
    # gauge covariance at one vertex
    loop, _, _ = collar(c, L)
    v = random.choice(loop + [(L + 1, 0), (0, 0), (L, L + 1)])
    a = random.randrange(n)

    def gt(cc):
        return {(s, t): m(a if s == v else E, x, inv(a) if t == v else E) for (s, t), x in cc.items()}

    for k in range(n):
        k2 = m(inv(a), k, a) if v == loop[0] else k
        assert gamma(gt(c), L, k) == gt(gamma(c, L, k2))
print("B1: the boundary symmetry respects every face and is covariant under gauge transformations")

count = 0
for trial in range(400):
    L, M = random.choice([(1, 2), (1, 3), (2, 3), (2, 4)])
    hc = random.randrange(n)
    u = {(x, y): random.randrange(n) for x in range(-R, R + 1) for y in range(-R, R + 1)}
    c = {}
    for (s, t) in all_edges(R):
        z = E
        if s[0] == t[0] and s[1] == 0 and s[0] > 0:  # edges crossing a ray from the centre
            z = hc
        c[(s, t)] = m(u[s], z, inv(u[t]))
    for (s, t) in all_edges(R):  # arbitrary inside the inner box
        inside = max(map(abs, s)) <= L and max(map(abs, t)) <= L
        onb = (s[0] == t[0] and abs(s[0]) == L) or (s[1] == t[1] and abs(s[1]) == L)
        if inside and not onb:
            c[(s, t)] = random.randrange(n)
    loopL, _, h = collar(c, L)
    loopM, _, h2 = collar(c, M)
    # transport from the inner base point to the outer one, straight down and left through the annulus
    path = [loopL[0]]
    while path[-1][0] > loopM[0][0]:
        path.append((path[-1][0] - 1, path[-1][1]))
    while path[-1][1] > loopM[0][1]:
        path.append((path[-1][0], path[-1][1] - 1))
    mu = m(E, *[get(c, path[i], path[i + 1]) for i in range(len(path) - 1)])
    assert h2 == m(inv(mu), h, mu)
    for k in centralizer(h):
        d = gamma(gamma(c, L, inv(k)), M, m(inv(mu), k, mu))
        # is d a gauge transform of c by g trivial on the inner box?
        g = {(x, y): E for x in range(-L, L + 1) for y in range(-L, L + 1)}
        frontier = list(g)
        adj = {}
        for (s, t) in all_edges(M + 1):
            adj.setdefault(s, []).append(t)
            adj.setdefault(t, []).append(s)
        while frontier:
            s = frontier.pop()
            for t in adj.get(s, []):
                if t not in g and max(map(abs, t)) <= M:
                    g[t] = m(inv(get(d, s, t)), g[s], get(c, s, t))
                    frontier.append(t)
        for (s, t) in all_edges(R):
            assert d[(s, t)] == m(g.get(s, E), c[(s, t)], inv(g.get(t, E))), (L, M, s, t, hc)
        count += 1
print("B2: charge conservation identity verified on %d (configuration, element) pairs" % count)
print("all checks passed")
