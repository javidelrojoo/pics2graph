"""
Helpers of ``WireTracing`` that work wire by wire, kept in a light module
(numpy and OpenCV only) so that the worker processes of ``WireAnalysis``
start quickly: they import only this module, not the whole package (skan,
pandas, matplotlib...). ``WireTracing`` re-exports these names.
"""
import contextlib
import sys

import cv2
import numpy as np


def resample_polyline(pts, step=1.0):
    """Points along the polyline every ``step`` px (first and last included)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    if n < 2:
        return pts.copy()
    d = np.empty(n)
    d[0] = 0.0
    np.cumsum(np.hypot(pts[1:, 0] - pts[:-1, 0], pts[1:, 1] - pts[:-1, 1]), out=d[1:])
    if d[-1] == 0:
        return pts[:1].copy()
    a = np.arange(0, d[-1], step)
    s = np.empty(len(a) + 1)
    s[:-1] = a
    s[-1] = d[-1]
    out = np.empty((len(s), 2))
    out[:, 0] = np.interp(s, d, pts[:, 0])
    out[:, 1] = np.interp(s, d, pts[:, 1])
    return out


def _bilinear(a, x, y):
    """Bilinear sample of the 2-D array ``a`` at float positions (clipped)."""
    hh, ww = a.shape
    x = np.clip(x, 0, max(ww - 1.001, 0))
    y = np.clip(y, 0, max(hh - 1.001, 0))
    xi = np.minimum(x.astype(int), max(ww - 2, 0))
    yi = np.minimum(y.astype(int), max(hh - 2, 0))
    fx, fy = x - xi, y - yi
    xj, yj = np.minimum(xi + 1, ww - 1), np.minimum(yi + 1, hh - 1)
    return ((a[yi, xi] * (1 - fx) + a[yi, xj] * fx) * (1 - fy)
            + (a[yj, xi] * (1 - fx) + a[yj, xj] * fx) * fy)


# -----------------------------------------------------------------------------
# Work done wire by wire, by chunks of wires: the same functions run here or in
# worker processes (``WireAnalysis._map_chunks``), so the result is the same.
# ``ctx`` holds the image, the dark background level and its reduction factor.
# -----------------------------------------------------------------------------
_WORKER = {}


@contextlib.contextmanager
def _without_main_module():
    """
    While worker processes are started: hide the main script from them.
    With "spawn" (always on Windows) every worker re-runs the main script
    unless it is guarded by ``if __name__ == "__main__"``; a script that runs
    an analysis at top level would run it again in each worker. The workers
    only need this module.
    """
    main = sys.modules.get("__main__")
    saved = {a: main.__dict__[a] for a in ("__file__", "__spec__")
             if main is not None and a in main.__dict__}
    try:
        if main is not None:
            main.__dict__.pop("__file__", None)
            main.__dict__["__spec__"] = None
        yield
    finally:
        if main is not None:
            main.__dict__.pop("__spec__", None)
            main.__dict__.update(saved)


def _worker_init(img, low, f):
    _WORKER.update(img=img, low=low, f=f)


def _worker_run(task):
    name, chunk, params = task
    return _CHUNK_FUNCS[name](_WORKER, chunk, params)


def _ctx_sample(ctx, q):
    """(gray, background) at float positions ``q`` (N x 2), bilinear."""
    q = np.atleast_2d(q)
    low, f = ctx["low"], ctx["f"]
    return (_bilinear(ctx["img"], q[:, 0], q[:, 1]),
            _bilinear(low, (q[:, 0] + 0.5) / f - 0.5, (q[:, 1] + 0.5) / f - 0.5))


def _ctx_sample_list(ctx, samples):
    """``_ctx_sample`` of a list of point arrays: list of (gray, bg)."""
    if not samples:
        return []
    g, bg = _ctx_sample(ctx, np.vstack(samples))
    cut = np.cumsum([len(s) for s in samples])[:-1]
    return list(zip(np.split(g, cut), np.split(bg, cut)))


def _split_chunk(ctx, wires, params):
    """``split_at_gaps`` of some wires: per wire (None, 0) when it is kept
    whole, else (pieces long enough, number of interior cuts)."""
    ds, n_gap, min_len, min_contrast = params
    res = [resample_polyline(p, ds) for p in wires]
    checked = [len(s) >= 2 * n_gap + 4 for s in res]
    sampled = iter(_ctx_sample_list(ctx, [s for s, c in zip(res, checked) if c]))
    out = []
    for s, c in zip(res, checked):
        if not c:
            out.append((None, 0))
            continue
        g, bg = next(sampled)
        ref = float(np.median(g - bg))
        if not ref > 0:
            out.append((None, 0))
            continue
        dark = (g - bg) < min_contrast * ref
        d = np.diff(np.r_[0, dark.astype(np.int8), 0])
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        keep = np.ones(len(s), bool)
        for a, e in zip(starts, ends):
            if e - a >= n_gap:
                keep[a:e] = False
        if keep.all():
            out.append((None, 0))
            continue
        d = np.diff(np.r_[0, keep.astype(np.int8), 0])
        pieces = [s[a:e] for a, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
        interior = sum(1 for a, e in zip(starts, ends)
                       if e - a >= n_gap and a > 0 and e < len(s))
        out.append(([q for q in pieces if len(q) >= 2 and polyline_length(q) >= min_len],
                    interior))
    return out


def _trim_chunk(ctx, wires, params):
    """Step 1 of ``extend_ends`` for some wires. Per wire: (ref, bends,
    first sample, last sample, number of samples, (a, b), samples or None),
    with ``a`` / ``b`` the cut at each end ignoring protected ends (None
    when that end is not cut); the samples are only kept if there is a cut."""
    ds, n_gap, max_trim, min_contrast = params
    res = [resample_polyline(p, ds) for p in wires]
    sampled = _ctx_sample_list(ctx, res)
    out = []
    for s, (g, bg) in zip(res, sampled):
        ref = float(np.median(g - bg))
        m = min(int(max_trim / ds), len(s) // 3)
        # dark background level near each end
        bends = (float(np.median(bg[:m + 1])), float(np.median(bg[len(s) - 1 - m:])))
        cuts = [None, None]
        if ref > 0 and len(s) >= 4 * n_gap:
            for e in (0, 1):
                # samples from the inside of the wire towards the tip
                idx = np.arange(m, -1, -1) if e == 0 else np.arange(len(s) - 1 - m, len(s))
                d = (g[idx] - bends[e]) < min_contrast * ref
                run = 0
                for k, v in enumerate(d):
                    run = run + 1 if v else 0
                    if run >= n_gap:
                        cut = idx[k - run + 1]      # first dark sample of the run
                        cuts[e] = cut + 1 if e == 0 else cut - 1
                        break
        out.append((ref, bends, s[0], s[-1], len(s), tuple(cuts),
                    s if cuts != [None, None] else None))
    return out


def _visible_length_of(img, w, p, ext):
    """``WireAnalysis._visible_length`` (``img``: the uint8 image)."""
    p = np.asarray(p, float)
    if ext[0] and len(p) > 2:
        p = p[1:]
    if ext[1] and len(p) > 2:
        p = p[:-1]
    s = resample_polyline(p, 0.5)
    if len(s) < 5:
        return polyline_length(p)
    H, W = img.shape
    xi = np.clip(np.round(s[:, 0]).astype(int), 0, W - 1)
    yi = np.clip(np.round(s[:, 1]).astype(int), 0, H - 1)
    r = int(round(1.5 * w)) + 1
    y0, y1 = max(yi.min() - r, 0), min(yi.max() + r + 1, H)
    x0, x1 = max(xi.min() - r, 0), min(xi.max() + r + 1, W)
    sub = img[y0:y1, x0:x1]
    bg = cv2.morphologyEx(sub, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    c = img[yi, xi].astype(np.float32) - bg[yi - y0, xi - x0].astype(np.float32)
    half = 0.5 * np.median(c)
    if not half > 0:
        return polyline_length(p)
    on = np.flatnonzero(c >= half)
    if len(on) < 2:
        return polyline_length(p)
    a, b = on[0], on[-1]
    # unless the end was bridged on purpose, cut where the tip fades
    a = 0 if ext[0] else a
    b = len(s) - 1 if ext[1] else b
    return polyline_length(s[a:b + 1])


def _visible_chunk(ctx, items, w):
    return [_visible_length_of(ctx["img"], w, p, ext) for p, ext in items]


def _segments_chunk(ctx, items, params):
    """Length and path of wire segments: items are (wire points, [(k0, k1,
    xa, ya, xb, yb), ...]) with k0, k1 indices in its 1 px resampling."""
    out = []
    for wire_pts, specs in items:
        p = resample_polyline(wire_pts, 1.0)
        res = []
        for k0, k1, xa, ya, xb, yb in specs:
            piece = p[k0:k1 + 1] if k1 > k0 else np.array([(xa, ya), (xb, yb)])
            res.append((float(polyline_length(piece)),
                        _path_string(resample_polyline(piece, 3.0))))
        out.append(res)
    return out


_CHUNK_FUNCS = {"split": _split_chunk, "trim": _trim_chunk,
                "visible": _visible_chunk, "segments": _segments_chunk}


def _path_string(pts):
    """"x,y;x,y;..." with one decimal (the ``path`` attribute of the graphs)."""
    return ";".join(f"{x:.1f},{y:.1f}" for x, y in np.asarray(pts).tolist())


def polyline_length(pts):
    pts = np.asarray(pts, float)
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0
