"""
Numba-compiled step loop of the wire tracer (``WireAnalysis._follow``).

It is a line-by-line port of the Python loop in ``WireTracing.py`` and gives
the same traces; it only runs much faster (the Python loop spends most of
its time in the overhead of many small numpy calls per step). It is used
when numba is installed and the orientation scores of the whole image fit
in one tile of the cache; otherwise the Python loop is used.
"""
import math
import numpy as np
from numba import njit

# float16 -> float64 of every bit pattern (the scores are stored as float16)
F16 = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)


@njit(cache=True)
def _bin(phi, K):
    return int(np.rint((phi % math.pi) * K / math.pi)) % K


@njit(cache=True)
def _sample1(R, lut, k, x, y, H, W):
    """WireAnalysis._sample for one point (clipped bilinear, 0 outside)."""
    if not (x >= 0 and x <= W - 1 and y >= 0 and y <= H - 1):
        return 0.0
    xc = min(max(x, 0.0), W - 1.001)
    yc = min(max(y, 0.0), H - 1.001)
    x0 = int(xc)
    y0 = int(yc)
    fx = xc - x0
    fy = yc - y0
    return (lut[R[k, y0, x0]] * (1 - fx) * (1 - fy) + lut[R[k, y0, x0 + 1]] * fx * (1 - fy)
            + lut[R[k, y0 + 1, x0]] * (1 - fx) * fy + lut[R[k, y0 + 1, x0 + 1]] * fx * fy)


@njit(cache=True)
def _probe(R, lut, K, H, W, px, py, phi, dist, offs, penalty, window, low):
    """WireAnalysis._probe: returns (qx, qy, diff, response)."""
    dth = math.pi / K
    c = math.cos(phi)
    s_ = math.sin(phi)
    nx, ny = -s_, c
    qx = px + c * dist
    qy = py + s_ * dist
    kb = _bin(phi, K)
    no = offs.shape[0]
    xa = 1e300
    xb = -1e300
    ya = 1e300
    yb = -1e300
    for i in range(no):
        x = qx + offs[i] * nx
        y = qy + offs[i] * ny
        xa = min(xa, x)
        xb = max(xb, x)
        ya = min(ya, y)
        yb = max(yb, y)
    fast = not (xa < 0 or ya < 0 or xb >= W - 1 or yb >= H - 1)
    kk = kb % K
    best = -1e300
    jo = 0
    for i in range(no):
        x = qx + offs[i] * nx
        y = qy + offs[i] * ny
        if fast:
            x0 = int(x)
            y0 = int(y)
            fx = x - x0
            fy = y - y0
            v = ((lut[R[kk, y0, x0]] * (1 - fx) + lut[R[kk, y0, x0 + 1]] * fx) * (1 - fy)
                 + (lut[R[kk, y0 + 1, x0]] * (1 - fx) + lut[R[kk, y0 + 1, x0 + 1]] * fx) * fy)
        else:
            v = _sample1(R, lut, kk, x, y, H, W)
        v = v - penalty[i] * low
        if v > best:
            best = v
            jo = i
    o = offs[jo]
    qx = qx + o * nx
    qy = qy + o * ny
    nw = 2 * window + 1
    rk = np.empty(nw)
    inside = 0 <= qx < W - 1 and 0 <= qy < H - 1
    xi = int(qx)
    yi = int(qy)
    fx = qx - xi
    fy = qy - yi
    for i in range(nw):
        k = ((kb + i - window) % K + K) % K
        if inside:
            rk[i] = ((lut[R[k, yi, xi]] * (1 - fx) + lut[R[k, yi, xi + 1]] * fx) * (1 - fy)
                     + (lut[R[k, yi + 1, xi]] * (1 - fx) + lut[R[k, yi + 1, xi + 1]] * fx) * fy)
        else:
            rk[i] = _sample1(R, lut, k, qx, qy, H, W)
    j = 0
    for i in range(1, nw):
        if rk[i] > rk[j]:
            j = i
    frac = 0.0
    if 0 < j < nw - 1:
        a, b, c2 = rk[j - 1], rk[j], rk[j + 1]
        den = a - 2 * b + c2
        if den < 0:
            frac = min(max(0.5 * (a - c2) / den, -0.5), 0.5)
    th_meas = (kb + (j - window) + frac) * dth
    diff = (th_meas - phi + math.pi / 2) % math.pi - math.pi / 2
    return qx, qy, diff, rk[j]


@njit(cache=True)
def _contrast(img, lowbg, f, x, y):
    lh, lw = lowbg.shape
    xi = int(x + 0.5)
    yi = int(y + 0.5)
    return float(img[yi, xi]) - float(lowbg[min(int(y / f), lh - 1), min(int(x / f), lw - 1)])


@njit(cache=True)
def follow(R, lut, Rmax, Rperp, img, lowbg, f, occ, K, p0x, p0y, phi, low, step, max_turn,
           max_gap, max_steps, window, n_mem, recovery, pass_steps, offs, penalty,
           check_dark, check_iso, check_clump, dark_contrast, max_dark, dim_contrast, max_dim,
           has_max_iso, max_isotropy, n_iso, side_contrast, side_d, n_side,
           n_clump, cdy, cdx, clump_density):
    """WireAnalysis._follow. Returns the (n, 2) array of visited points."""
    H, W = img.shape
    lh, lw = lowbg.shape
    cap = max_steps * (max_gap + 1) + 2
    pts = np.empty((cap, 2))
    npts = 0
    hist = np.empty((max_steps + 2, 2))
    hs, he = 0, 1
    hist[0, 0] = p0x
    hist[0, 1] = p0y
    px, py = p0x, p0y
    run_start = -1
    checks = check_dark or check_iso
    cons = np.empty(cap + 2)
    ncons = 0
    if checks:
        cons[0] = _contrast(img, lowbg, f, px, py)
        ncons = 1
    dark_start, dark_px = -1, 0.0
    dim_start, dim_px = -1, 0.0
    clump_start = -1
    iso_start = -1
    ref = 0.0
    nd = cdy.shape[0]
    ns_side = side_d.shape[0]
    for _ in range(max_steps):
        hl = he - hs
        if hl > n_mem // 2 + 1:
            m = min(n_mem, hl - 1)
            vx = hist[he - 1, 0] - hist[he - 1 - m, 0]
            vy = hist[he - 1, 1] - hist[he - 1 - m, 1]
            prior = math.atan2(vy, vx)
            dphi = (phi - prior + math.pi) % (2 * math.pi) - math.pi
            phi = prior + min(max(dphi, -max_turn), max_turn)
        qx, qy, diff, resp = _probe(R, lut, K, H, W, px, py, phi, step, offs, penalty,
                                    window, low)
        jump = 1
        phi_used = phi
        recovered = False
        if resp < low and recovery:
            found = False
            bx = by = bd = br = bph = 0.0
            for m in range(1, recovery + 1):
                for sgn in (1, -1):
                    ph = phi + (m * sgn) * max_turn
                    q2x, q2y, d2, r2 = _probe(R, lut, K, H, W, px, py, ph, step, offs,
                                              penalty, window, low)
                    if r2 >= low and abs(d2) <= max_turn and (not found or r2 > br):
                        found = True
                        bx, by, bd, br, bph = q2x, q2y, d2, r2, ph
            if found:
                qx, qy, diff, resp, phi_used = bx, by, bd, br, bph
                recovered = phi_used != phi
        if resp < low:
            for jj in range(2, max_gap + 2):
                jump = jj
                qx, qy, diff, resp = _probe(R, lut, K, H, W, px, py, phi, step * jj, offs,
                                            penalty, window, low)
                if resp >= low:
                    break
        if resp < low or not (0 <= qx <= W - 1 and 0 <= qy <= H - 1):
            return pts[:npts] if run_start < 0 else pts[:run_start]
        if jump > 1:
            for t in range(1, jump):
                pts[npts, 0] = px + (qx - px) * t / jump
                pts[npts, 1] = py + (qy - py) * t / jump
                npts += 1
                if checks:
                    cons[ncons] = _contrast(img, lowbg, f, pts[npts - 1, 0], pts[npts - 1, 1])
                    ncons += 1
        if checks:
            cons[ncons] = _contrast(img, lowbg, f, qx, qy)
            ncons += 1
            if ncons < 8 or ncons % 8 == 0:
                srt = np.sort(cons[max(0, ncons - 80):ncons])
                ref = srt[(3 * (srt.shape[0] - 1)) // 4]
        if check_dark:
            seg = math.hypot(qx - px, qy - py)
            ns = max(1, int(math.ceil(seg / 0.5)))
            thr_d = dark_contrast * ref
            thr_m = dim_contrast * ref if dim_contrast != 0 else -np.inf
            k0 = npts - (jump - 1)
            for m_ in range(ns):
                x_ = px + (qx - px) * (m_ + 1) / ns
                y_ = py + (qy - py) * (m_ + 1) / ns
                c_ = _contrast(img, lowbg, f, x_, y_)
                if c_ < thr_m:
                    if dim_start < 0:
                        dim_start = k0 + min(int(m_ * jump / ns), jump - 1)
                    dim_px += seg / ns
                else:
                    dim_start, dim_px = -1, 0.0
                if c_ < thr_d:
                    if dark_start < 0:
                        dark_start = k0 + min(int(m_ * jump / ns), jump - 1)
                    dark_px += seg / ns
                else:
                    dark_start, dark_px = -1, 0.0
            if dim_start >= 0 and dim_px > max_dim:
                cut = dim_start if run_start < 0 else min(dim_start, run_start)
                return pts[:cut]
            if dark_start >= 0 and dark_px >= max_dark:
                cut = dark_start if run_start < 0 else min(dark_start, run_start)
                return pts[:cut]
        if check_clump:
            xi = int(np.rint(qx))
            yi = int(np.rint(qy))
            thr = float(lowbg[min(int(qy / f), lh - 1), min(int(qx / f), lw - 1)]) + 0.5 * ref
            cnt = 0
            hit = 0
            for i in range(nd):
                ys = cdy[i] + yi
                xs = cdx[i] + xi
                if ys >= 0 and ys < H and xs >= 0 and xs < W:
                    cnt += 1
                    if img[ys, xs] > thr:
                        hit += 1
            if cnt > 0 and hit / cnt > clump_density:
                if clump_start < 0:
                    clump_start = npts
                if npts + 1 - clump_start > n_clump:
                    cut = clump_start if run_start < 0 else min(clump_start, run_start)
                    return pts[:cut]
            else:
                clump_start = -1
        if check_iso:
            ph2 = phi_used + diff
            xi = int(np.rint(qx))
            yi = int(np.rint(qy))
            rm = lut[Rmax[yi, xi]]
            unres = False
            if has_max_iso and rm > 0 and lut[Rperp[yi, xi]] >= max_isotropy * rm:
                unres = True
            else:
                thr = float(lowbg[min(int(qy / f), lh - 1), min(int(qx / f), lw - 1)]) \
                    + side_contrast * ref
                sn, cs = math.sin(ph2), math.cos(ph2)
                m1 = np.inf
                m2 = np.inf
                for i in range(ns_side):
                    xs = int(min(max(np.rint(qx - sn * side_d[i]), 0), W - 1))
                    ys = int(min(max(np.rint(qy + cs * side_d[i]), 0), H - 1))
                    v = float(img[ys, xs])
                    if i < n_side:
                        m1 = min(m1, v)
                    else:
                        m2 = min(m2, v)
                unres = m1 > thr and m2 > thr
            if unres:
                if iso_start < 0:
                    iso_start = npts
                if npts + 1 - iso_start > n_iso:
                    cut = iso_start if run_start < 0 else min(iso_start, run_start)
                    return pts[:cut]
            else:
                iso_start = -1
        xi = int(np.rint(qx))
        yi = int(np.rint(qy))
        b = _bin(phi_used + diff, K)
        if (occ[yi, xi] >> b) & 1:
            if run_start < 0:
                run_start = npts
            if npts + 1 - run_start > pass_steps:
                return pts[:run_start]
        else:
            run_start = -1
        phi = phi_used + min(max(diff, -max_turn), max_turn)
        px, py = qx, qy
        pts[npts, 0] = px
        pts[npts, 1] = py
        npts += 1
        hist[he, 0] = px
        hist[he, 1] = py
        he += 1
        if recovered:
            hs = he - 2
    return pts[:npts]
