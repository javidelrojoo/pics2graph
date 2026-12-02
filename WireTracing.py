"""
WireTracing
===========

Extraction of the connection graph of a nanowire network **directly from the
grayscale photomicrograph**, without binarizing or skeletonizing it. Each node
of the resulting graph is a whole wire (not a wire segment between two
junctions), and each edge is a contact between two wires.

How it works
------------
1. **Orientation scores.** The image is filtered with a bank of elongated
   ridge filters (second derivative of an anisotropic Gaussian) at
   ``n_orientations`` angles. ``R[k, y, x]`` is the "wire-ness" of pixel
   (x, y) along orientation k, in units of wire contrast (gray levels above
   the local background). Where two wires cross, each one keeps responding in
   its own orientation layer, which is the information a binary image and its
   skeleton throw away.
2. **Tracing.** Starting from the strongest ridge points, each wire is
   followed in both directions, step by step, staying in the orientation
   layers close to its current direction. At a crossing the other wire lives
   in a different layer, so the tracer goes straight through instead of
   turning or stopping. Short dim stretches (``max_gap``) are bridged.
3. **Joining.** Pieces of the same wire that the tracer could not connect
   (shallow-angle crossings, bright clumps, dim spots) are joined when their
   ends are close and their directions continue smoothly.
4. **Contacts.** Two wires are in contact when their center lines come
   within ``contact_distance`` of each other (crossings, side contacts) or an
   end of one is within ``end_tolerance`` of the other (a wire ending on
   another). Wires touching an electrode mask get ``Vin_*`` / ``Vout_*``
   neighbours, as in ``SkeletonAnalysis``.

Result
------
* ``WA.wires``: list of polylines, one ``(n, 2)`` array of (x, y) per wire.
* ``WA.L``: graph whose nodes are wires (attributes ``x``, ``y`` centroid,
  ``length``, endpoints ``x0, y0, x1, y1`` and ``path``, the polyline as
  ``"x,y;x,y;..."``) and edges are contacts (attributes ``x``, ``y``).
  Electrode nodes are called ``Vin_i`` / ``Vout_i`` as before.
* ``WA.G``: spatial graph equivalent to ``SkeletonAnalysis.G`` (nodes =
  contacts, edges = wire pieces between consecutive contacts), for
  comparison and for the existing plotting functions.
"""

import math
from collections import OrderedDict

import collections
import itertools
import os
import numpy as np
import cv2
import networkx as nx
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree

# Reuse the loaders and the scikit-image compatibility helpers
from SkeletonAnalysis import (_as_gray_uint8, _load_mask, remove_small_objects,
                              keep_electrode_paths)

from _wire_workers import (resample_polyline, polyline_length, _path_string,
                           _without_main_module, _worker_init, _worker_run, _ctx_sample,
                           _ctx_sample_list, _visible_length_of, _CHUNK_FUNCS)

try:            # compiled step loop of the tracer (optional, much faster)
    import _trace_numba
except ImportError:
    _trace_numba = None


# -----------------------------------------------------------------------------
# Filters
# -----------------------------------------------------------------------------
def ridge_kernel(theta, sigma_across, sigma_along):
    """
    Elongated ridge detector oriented along ``theta`` (radians, x right, y
    down): minus the second derivative across the wire of an anisotropic
    Gaussian. Zero mean, so a smooth background gives no response.
    """
    half = int(np.ceil(3 * max(sigma_across, sigma_along)))
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    c, s = np.cos(theta), np.sin(theta)
    v = x * c + y * s            # along the wire
    u = -x * s + y * c           # across the wire
    g = np.exp(-u ** 2 / (2 * sigma_across ** 2) - v ** 2 / (2 * sigma_along ** 2))
    k = (1 - u ** 2 / sigma_across ** 2) * g
    k -= k.mean()
    return k.astype(np.float32)


def _line_response_scale(width, sigma_across, sigma_along, blur=0.7):
    """Response of the kernel to an ideal straight wire of contrast 1."""
    size = int(8 * max(sigma_across, sigma_along, width)) | 1
    img = np.zeros((size, size), np.float32)
    c = size // 2
    ss = 8
    big = np.zeros((size * ss, size * ss), np.uint8)
    cv2.line(big, (0, c * ss + ss // 2), (size * ss - 1, c * ss + ss // 2), 255,
             thickness=max(int(round(width * ss)), 1))
    img = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    img = cv2.GaussianBlur(img, (0, 0), blur)
    k = ridge_kernel(0.0, sigma_across, sigma_along)
    r = cv2.filter2D(img, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    return float(r[c - 1:c + 2, c].max())


def estimate_noise(img):
    """Standard deviation of the pixel noise (Immerkaer, 1996)."""
    img = img.astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(img, cv2.CV_32F, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(r).mean() / 6)


def estimate_wire_width(img, n=3000, seed=0):
    """
    Typical wire width in px (bright wires on a darker background), measured
    as the full width at half maximum of the intensity profile across the
    strongest ridges, corrected for the blur of a typical optical system.
    Returns None if no clear wires are found.
    """
    from scipy.ndimage import map_coordinates
    img = np.asarray(img)
    if len(np.unique(img[::7, ::7])) <= 2:
        # binary image: twice the distance to the background along the skeleton
        from skimage.morphology import skeletonize
        fg = img > img.min()
        dist = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)
        d = dist[skeletonize(fg)]
        return float(2 * np.median(d) - 1) if d.size else None
    img = img.astype(np.float32)
    g = cv2.GaussianBlur(img, (0, 0), 1.5)
    dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    lam = ((dxx + dyy) - np.sqrt((dxx - dyy) ** 2 + 4 * dxy ** 2)) / 2
    resp = -lam
    peaks = (resp == cv2.dilate(resp, np.ones((5, 5), np.uint8))) & (resp > np.percentile(resp, 99))
    ys, xs = np.nonzero(peaks)
    if len(ys) == 0:
        return None
    if len(ys) > n:
        sel = np.random.default_rng(seed).choice(len(ys), n, replace=False)
        ys, xs = ys[sel], xs[sel]
    # direction across the ridge: eigenvector of the most negative eigenvalue
    a, b, l = dxx[ys, xs], dxy[ys, xs], lam[ys, xs]
    vx, vy = b.copy(), l - a
    nrm = np.hypot(vx, vy)
    flat = nrm < 1e-6
    vx[flat], vy[flat], nrm[flat] = 1, 0, 1
    vx, vy = vx / nrm, vy / nrm
    t = np.arange(-10, 10.01, 0.25)
    X = xs[:, None] + t[None, :] * vx[:, None]
    Y = ys[:, None] + t[None, :] * vy[:, None]
    prof = map_coordinates(img, [Y.ravel(), X.ravel()], order=1, mode="nearest").reshape(X.shape)
    c0 = len(t) // 2
    widths = []
    for p in prof:
        i = c0 - 2 + int(np.argmax(p[c0 - 2:c0 + 3]))
        peak = p[i]
        bgl = np.median(np.sort(p[:i])[:8]) if i > 8 else p[0]
        bgr = np.median(np.sort(p[i + 1:])[:8]) if len(p) - i > 9 else p[-1]
        if peak - max(bgl, bgr) < 10:
            continue
        hl, hr = (peak + bgl) / 2, (peak + bgr) / 2
        j = i
        while j > 0 and p[j] > hl:
            j -= 1
        if j == 0:
            continue
        xl = t[j] + (hl - p[j]) / (p[j + 1] - p[j]) * 0.25
        j = i
        while j < len(p) - 1 and p[j] > hr:
            j += 1
        if j == len(p) - 1:
            continue
        xr = t[j - 1] + (p[j - 1] - hr) / (p[j - 1] - p[j]) * 0.25
        widths.append(xr - xl)
    if not widths:
        return None
    fwhm = float(np.median(widths))
    return float(np.sqrt(max(fwhm ** 2 - 3.5, 1.0)))


def line_opening(img, length, n_orientations=16):
    """
    Maximum over ``n_orientations`` of the grayscale opening of ``img`` with a
    straight segment of ``length`` px. A pixel keeps its brightness only if a
    segment that long fits through bright pixels: wires survive (they are
    continuous along their direction), isolated spots and rows of spots with
    darker gaps between them do not.
    """
    img = np.asarray(img)
    L = int(round(length)) | 1
    c = L // 2
    out = np.zeros_like(img)
    for th in np.arange(n_orientations) * np.pi / n_orientations:
        k = np.zeros((L, L), np.uint8)
        dx, dy = np.cos(th) * c, np.sin(th) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))),
                 (int(round(c + dx)), int(round(c + dy))), 1, 1)
        np.maximum(out, cv2.morphologyEx(img, cv2.MORPH_OPEN, k), out=out)
    return out


def empty_margin_mask(img, grow=5, min_area=2000):
    """
    Empty areas of a stitched mosaic: regions that are exactly 0, touch the
    image border and cover at least ``min_area`` px, grown by ``grow`` px.
    Their straight edges would otherwise be traced as wires. None if there
    are none.
    """
    zero = (np.asarray(img) == 0).astype(np.uint8)
    if not zero.any():
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(zero, connectivity=8)
    H, W = zero.shape
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area >= min_area and (x == 0 or y == 0 or x + w == W or y + h == H):
            keep[i] = True
    if not keep.any():
        return None
    mask = keep[lab].astype(np.uint8)
    if grow > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
    return mask.astype(bool)


# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------
def smooth_polyline(pts, window=5):
    """Moving average of the points (ends kept fixed), removes tracing jitter."""
    pts = np.asarray(pts, float)
    if window < 2 or len(pts) <= window:
        return pts
    k = np.ones(window) / window
    pad = window // 2
    ext = np.vstack([np.repeat(pts[:1], pad, 0), pts, np.repeat(pts[-1:], pad, 0)])
    out = np.c_[np.convolve(ext[:, 0], k, "valid"), np.convolve(ext[:, 1], k, "valid")]
    out[0], out[-1] = pts[0], pts[-1]
    return out


def _end_tangent(pts, end, span=6.0):
    """Unit vector pointing *outwards* from one end of the polyline."""
    pts = np.asarray(pts, float)
    if end == 0:
        a, rest = pts[0], pts[1:]
    else:
        a, rest = pts[-1], pts[-2::-1]
    if len(rest) == 0:
        return np.array([1.0, 0.0])
    d = np.hypot(*(rest - a).T)
    i = int(np.searchsorted(d, span)) if d[-1] >= span else len(rest) - 1
    i = min(i, len(rest) - 1)
    v = a - rest[i]
    n = np.hypot(*v)
    return v / n if n > 0 else np.array([1.0, 0.0])


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


# -----------------------------------------------------------------------------
# Main class
# -----------------------------------------------------------------------------
class WireAnalysis:
    """
    Graph of whole wires from a grayscale micrograph.

    Parameters
    ----------
    img_path, img : path to the micrograph, or the image as an array (gray or
        RGB, any dtype). Wires must be brighter than the background (optical
        dark field, SEM); for bright-field images pass ``invert=True``.
    wire_width : approximate width of a wire in pixels; estimated from the
        image when None.
    """

    # ``short_wires``: continuity length and shortest wire, in wire widths
    SHORT_CONTINUITY = 3.0
    SHORT_MIN_LENGTH = 2.5

    def __init__(self, img_path=None, img=None, wire_width=None, invert=False):
        if img_path is None and img is None:
            raise ValueError("Pass img_path or img.")
        self.img_path = img_path
        if img is None:
            img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(f"Could not read the image: {img_path}")
            if img.ndim == 3:
                img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)
        self.img = _as_gray_uint8(img)
        self.invert = bool(invert)
        if invert:
            self.img = 255 - self.img
        # A binary image has flat-topped wires with sharp edges, which give two
        # ridges (one per edge). Blurring it turns each wire into one ridge.
        self.is_binary = len(np.unique(self.img[::7, ::7])) <= 2
        self.img_original = self.img
        self.original_img_path = img_path
        if wire_width is None:
            wire_width = estimate_wire_width(self.img) or 3.0
        self.wire_width = float(wire_width)
        if self.is_binary:
            self.img = cv2.GaussianBlur(self.img, (0, 0), max(0.7, 0.4 * self.wire_width))
        self.has_electrodes = False
        self.exclude_mask = None
        self.removed_wires = set()    # wires deleted by hand (indices into self.wires)
        self.progress = None          # callback(stage, fraction 0-1 overall, detail)
        self._stage = None
        self._last_report = 0.0
        self.wires = []

    # --------------------------------------------------------------- progress
    # Share of the total time of each stage (measured on M1/M3/M4 sized images)
    STAGES = [("Filtering the image", 0.15), ("Tracing wires", 0.63),
              ("Joining pieces of wires", 0.05), ("Closing gaps at wire ends", 0.04),
              ("Finding contacts", 0.05), ("Measuring wires", 0.06),
              ("Building the graph", 0.02)]

    def _report(self, stage, frac=0.0, detail="", force=False):
        """Send progress to ``self.progress`` (at most ~4 times per second)."""
        if self.progress is None:
            return
        import time
        now = time.time()
        if not force and stage == self._stage and now - self._last_report < 0.25:
            return
        self._stage, self._last_report = stage, now
        done, share = 0.0, 0.0
        for name, w in self.STAGES:
            if name == stage:
                share = w
                break
            done += w
        try:
            self.progress(stage, min(1.0, done + share * min(max(frac, 0.0), 1.0)), detail)
        except Exception:
            pass                        # a broken display must not stop the analysis

    # ------------------------------------------------------------------ input
    def load_electrodes(self, path1, path2):
        """Load the Vin and Vout masks, given as paths or as arrays."""
        m1 = binary_fill_holes(_load_mask(path1) > 0)
        m2 = binary_fill_holes(_load_mask(path2) > 0)
        self.electrode_mask1 = remove_small_objects(m1, max_size=500)
        self.electrode_mask2 = remove_small_objects(m2, max_size=500)
        self.has_electrodes = True

    def load_exclusion(self, mask):
        """
        Areas to ignore (path or array; nonzero = ignore), e.g. a region of
        dust or substrate outside the network that is still traced. No wire is
        traced inside them.
        """
        m = _load_mask(mask) > 0
        if m.shape != self.img.shape[:2]:
            raise ValueError(f"The exclusion mask is {m.shape}, the image {self.img.shape[:2]}.")
        self.exclude_mask = m if self.exclude_mask is None else (self.exclude_mask | m)

    # ------------------------------------------------------ 1. orientation scores
    def orientation_scores(self, n_orientations=16, sigma_across=None, sigma_along=None,
                           tile_size=256, max_cache_mb=1024, continuity_length=None):
        """
        Set up the orientation scores: the ridge response of every pixel along
        each of ``n_orientations`` directions, in gray levels of wire contrast.

        They are computed by tiles of ``tile_size`` px on demand and kept in a
        cache of at most ``max_cache_mb`` MB, so memory does not grow with
        n_orientations x image size (a 450 Mpx mosaic would need ~14 GB
        otherwise). This pass also stores, per pixel, the best response
        (``self.R_max``) and its orientation (``self.R_arg``), used for seeds.
        """
        w = self.wire_width
        sa = sigma_across or max(0.8, 0.35 * w)
        sl = sigma_along or max(3.0, 1.3 * w)
        self.sigma_across, self.sigma_along = sa, sl
        # Continuity: how much of each pixel's contrast survives an opening by
        # line segments of length L (~1 on a wire, ~0 on dots and rows of dots
        # with gaps). Used to judge seeds and traces, not to filter the image.
        L = continuity_length if continuity_length is not None else 5 * w
        self.continuity_length = L
        self._src = self.img
        if L and L >= 3:
            r_bg = int(round(1.5 * w)) + 1
            disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_bg + 1,) * 2)
            self._bg = cv2.morphologyEx(self.img, cv2.MORPH_OPEN, disk)
            self._cont = line_opening(self.img, L, n_orientations)
        else:
            self._bg = self._cont = None
        K = int(n_orientations)
        if K > 32:
            raise ValueError("n_orientations must be <= 32.")
        self.n_orientations = K
        self.thetas = np.arange(K) * np.pi / K
        scale = _line_response_scale(w, sa, sl)
        self._kernels = [ridge_kernel(th, sa, sl) / scale for th in self.thetas]
        self._pad = self._kernels[0].shape[0] // 2
        H, W = self.img.shape
        # Whole image as a single tile when it fits in the cache (fastest)
        if K * (H + 1) * (W + 1) * 2 <= max_cache_mb * 2 ** 20:
            tile_size = max(H, W)
        self._tile = int(tile_size)
        tile_bytes = K * (min(self._tile, H) + 1) * (min(self._tile, W) + 1) * 2
        self._cache_max = max(4, int(max_cache_mb * 2 ** 20 // tile_bytes))
        self._cache = OrderedDict()
        inside = (self.electrode_mask1 | self.electrode_mask2) if self.has_electrodes else None
        if self.exclude_mask is not None:
            inside = self.exclude_mask if inside is None else (inside | self.exclude_mask)
        margin = empty_margin_mask(self.img, int(round(2 * sa + w)))
        self.margin_mask = margin
        if margin is not None:
            inside = margin if inside is None else (inside | margin)
        self._inside = inside

        H, W = self.img.shape
        T = self._tile
        self.R_max = np.zeros((H, W), np.float16)
        self.R_arg = np.zeros((H, W), np.uint8)
        self.R_perp = np.zeros((H, W), np.float16)
        n_ty, n_tx = (H + T - 1) // T, (W + T - 1) // T
        self._report("Filtering the image", 0.0, f"{K} orientations", force=True)
        for ty in range(n_ty):
            for tx in range(n_tx):
                self._setup_block = (ty * n_tx + tx, n_ty * n_tx)
                R = self._get_tile(ty, tx)
                h, w_ = min(T, H - ty * T), min(T, W - tx * T)
                r = R[:, :h, :w_]
                arg = r.argmax(0)
                sl_ = (slice(ty * T, ty * T + h), slice(tx * T, tx * T + w_))
                self.R_arg[sl_] = arg
                self.R_max[sl_] = r.max(0)
                # response across the best orientation: ~0 on a wire, as large
                # as R_max on a round spot (dust, a particle, a blurred dot)
                perp = ((arg.astype(np.intp) + K // 2) % K)[None]
                self.R_perp[sl_] = np.take_along_axis(r, perp, 0)[0]
        self._setup_block = None
        # Noise of the response, in the same units (for automatic thresholds)
        knorm = float(np.sqrt((self._kernels[0] ** 2).sum()))
        self.noise = estimate_noise(self.img) * knorm

    def _get_tile(self, ty, tx):
        """Orientation scores of one tile (K x (T+1) x (T+1), float16), cached."""
        key = (ty, tx)
        R = self._cache.get(key)
        if R is not None:
            self._cache.move_to_end(key)
            return R
        H, W = self.img.shape
        T, P = self._tile, self._pad
        y0, x0 = ty * T, tx * T
        y1, x1 = min(y0 + T + 1, H), min(x0 + T + 1, W)
        ya, yb = max(y0 - P, 0), min(y1 + P, H)
        xa, xb = max(x0 - P, 0), min(x1 + P, W)
        crop = self._src[ya:yb, xa:xb].astype(np.float32)
        top, left = P - (y0 - ya), P - (x0 - xa)
        bottom, right = P - (yb - y1), P - (xb - x1)
        if top or left or bottom or right:
            crop = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REFLECT)
        h, w_ = y1 - y0, x1 - x0
        R = np.zeros((self.n_orientations, h + 1, w_ + 1), np.float16)
        blk = getattr(self, "_setup_block", None)
        for k, ker in enumerate(self._kernels):
            if blk is not None:
                b, nb = blk
                self._report("Filtering the image", (b + k / len(self._kernels)) / nb,
                             f"orientation {k + 1} of {len(self._kernels)}"
                             + (f", block {b + 1} of {nb}" if nb > 1 else ""))
            r = cv2.filter2D(crop, cv2.CV_32F, ker, borderType=cv2.BORDER_CONSTANT)
            R[k, :h, :w_] = np.maximum(r[P:P + h, P:P + w_], 0)
        if self._inside is not None:
            R[:, :h, :w_][:, self._inside[y0:y1, x0:x1]] = 0
        self._cache[key] = R
        if len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)
        return R

    # ---------------------------------------------------------------- sampling
    def _sample(self, k, xs, ys):
        """Bilinear sample of the scores of layer(s) ``k`` at float positions."""
        H, W = self.img.shape
        T = self._tile
        xs = np.asarray(xs, np.float64)
        ys = np.asarray(ys, np.float64)
        ok = (xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1)
        x = np.clip(xs, 0, W - 1.001)
        y = np.clip(ys, 0, H - 1.001)
        x0 = x.astype(np.intp)
        y0 = y.astype(np.intp)
        fx = x - x0
        fy = y - y0
        k = np.broadcast_to(np.asarray(k, np.intp) % self.n_orientations, x0.shape)
        tx, ty = x0 // T, y0 // T
        out = np.empty(x0.shape, np.float64)
        if (tx == tx.flat[0]).all() and (ty == ty.flat[0]).all():
            groups = [(int(ty.flat[0]), int(tx.flat[0]), slice(None))]
        else:
            keys = ty * (W // T + 2) + tx
            groups = [(int(ty[keys == u][0]), int(tx[keys == u][0]), keys == u)
                      for u in np.unique(keys)]
        for gy, gx, sel in groups:
            R = self._get_tile(gy, gx)
            lx, ly = x0[sel] - gx * T, y0[sel] - gy * T
            kk, ax, ay = k[sel], fx[sel], fy[sel]
            out[sel] = (R[kk, ly, lx] * (1 - ax) * (1 - ay) + R[kk, ly, lx + 1] * ax * (1 - ay)
                        + R[kk, ly + 1, lx] * (1 - ax) * ay + R[kk, ly + 1, lx + 1] * ax * ay)
        return np.where(ok, out, 0.0)

    def _sample_line(self, k, q, n, offs):
        """Scores of layer ``k`` at the points ``q + offs * n`` (fast path)."""
        H, W = self.img.shape
        T = self._tile
        xs = q[0] + offs * n[0]
        ys = q[1] + offs * n[1]
        xa, xb, ya, yb = xs.min(), xs.max(), ys.min(), ys.max()
        if xa < 0 or ya < 0 or xb >= W - 1 or yb >= H - 1:
            return self._sample(k, xs, ys)
        tx, ty = int(xa) // T, int(ya) // T
        if int(xb) // T != tx or int(yb) // T != ty:
            return self._sample(k, xs, ys)
        Rk = self._get_tile(ty, tx)[k % self.n_orientations]
        xs = xs - tx * T
        ys = ys - ty * T
        x0 = xs.astype(np.intp)
        y0 = ys.astype(np.intp)
        fx = xs - x0
        fy = ys - y0
        return ((Rk[y0, x0] * (1 - fx) + Rk[y0, x0 + 1] * fx) * (1 - fy)
                + (Rk[y0 + 1, x0] * (1 - fx) + Rk[y0 + 1, x0 + 1] * fx) * fy)

    def _sample_layers(self, ks, x, y):
        """Scores of the layers ``ks`` at one point (fast path)."""
        H, W = self.img.shape
        if not (0 <= x < W - 1 and 0 <= y < H - 1):
            return self._sample(ks, np.full(len(ks), x), np.full(len(ks), y))
        T = self._tile
        xi, yi = int(x), int(y)
        tx, ty = xi // T, yi // T
        R = self._get_tile(ty, tx)
        lx, ly = xi - tx * T, yi - ty * T
        fx, fy = x - xi, y - yi
        ks = ks % self.n_orientations
        blk = R[ks, ly:ly + 2, lx:lx + 2].astype(np.float64)
        return ((blk[:, 0, 0] * (1 - fx) + blk[:, 0, 1] * fx) * (1 - fy)
                + (blk[:, 1, 0] * (1 - fx) + blk[:, 1, 1] * fx) * fy)

    def _occupied(self, k, x, y):
        return bool((int(self.occupancy[y, x]) >> (k % self.n_orientations)) & 1)

    def _bin(self, phi):
        """Orientation index of a heading angle (any direction)."""
        K = self.n_orientations
        return int(round((phi % np.pi) * K / np.pi)) % K

    # --------------------------------------------------------------- 2. tracing
    def _probe(self, p, phi, dist, offs, window, low):
        """
        Look ``dist`` px ahead of ``p`` along heading ``phi``: re-center on the
        ridge (lateral offsets ``offs``) and measure the local orientation among
        the layers within ``window`` of ``phi``. Returns (point, signed
        orientation difference w.r.t. phi, response).
        """
        dth = np.pi / self.n_orientations
        c, s_ = math.cos(phi), math.sin(phi)
        n = (-s_, c)
        q = np.array([p[0] + c * dist, p[1] + s_ * dist])
        kb = self._bin(phi)
        r = self._sample_line(kb, q, n, offs) - self._offs_penalty * low
        o = offs[int(np.argmax(r))]
        q = np.array([q[0] + o * n[0], q[1] + o * n[1]])
        nw = 2 * window + 1
        rk = self._sample_layers(kb + np.arange(-window, window + 1), q[0], q[1])
        j = int(np.argmax(rk))
        frac = 0.0
        if 0 < j < nw - 1:
            a, b, c = rk[j - 1], rk[j], rk[j + 1]
            den = a - 2 * b + c
            if den < 0:
                frac = min(max(0.5 * float(a - c) / float(den), -0.5), 0.5)
        th_meas = (kb + (j - window) + frac) * dth
        diff = (th_meas - phi + np.pi / 2) % np.pi - np.pi / 2
        return q, diff, float(rk[j])

    def _follow(self, p, phi, low, step, max_turn, max_gap, search, max_steps,
                window=1, memory=None, recovery=2, pass_length=None,
                dark_contrast=None, max_dark=None, max_isotropy=None, max_unresolved=None,
                side_contrast=0.5, dim_contrast=None, max_dim=None,
                clump_density=None, max_clump=None):
        """
        Follow a ridge from point ``p`` with heading ``phi`` (radians, direction
        of travel). Returns the list of visited points (excluding ``p``).

        At each step the tracer moves ``step`` px ahead, re-centers itself on
        the ridge (at most ``search`` px sideways) and measures the local
        orientation among the layers within ``window`` of its heading. The
        heading follows that measurement, but turns at most ``max_turn`` per
        step relative to the direction of the last ``memory`` px of the
        trace, so a crossing wire cannot pull the tracer off its own wire.

        When the ridge is lost straight ahead the tracer first tries sharper
        turns (up to ``recovery`` extra multiples of ``max_turn``, for tightly
        bent wires) and then jumps over gaps of up to ``max_gap`` steps.

        Two checks on the image itself stop the tracer where the ridge
        response is misleading (the elongated filters leak along a wire past
        its tip, across dark gaps and through clumps of wires):

        * **Dark gap.** A run of at least ``max_dark`` px whose gray level is
          below ``dark_contrast`` x the wire's own contrast (above the dark
          background, ``_low_background``): the wire ends there, whatever the
          ridge response says.
        * **Another, dimmer wire.** A run of more than ``max_dim`` px below
          ``dim_contrast`` x the wire's contrast: the tracer has left its wire
          (which ended) for a dimmer one that continues in the same direction.
        * **Unresolved clump.** A run of more than ``max_unresolved`` px where
          the image does not show which way the wire goes, as inside a tangle
          of wires: there is no dark background on either side of the trace
          (within 1 to 3 widths, brighter than ``side_contrast`` x the wire's
          contrast on both sides), or the response across the heading is at
          least ``max_isotropy`` x the best one (``R_perp / R_max``). A
          crossing with another wire is much shorter than that and is passed
          through.

        * **Clump.** A run of more than ``max_clump`` px where more than
          ``clump_density`` of the disk of radius 3 widths around the trace is
          covered by wires (brighter than half the wire's contrast): a dense
          tangle, where which wire continues where cannot be told apart.

        In all cases the run is dropped and the trace ends where it began.
        """
        if self._use_numba():
            return self._follow_numba(p, phi, low, step, max_turn, max_gap, search, max_steps,
                                      window, memory, recovery, pass_length, dark_contrast,
                                      max_dark, max_isotropy, max_unresolved, side_contrast,
                                      dim_contrast, max_dim, clump_density, max_clump)
        offs = np.arange(-search, search + 1e-9, 0.25)
        self._offs_penalty = 0.3 * np.abs(offs)
        H, W = self.img.shape
        memory = memory or 6 * self.wire_width
        n_mem = max(1, int(round(memory / step)))
        pts = []
        hist = [np.asarray(p, float)]
        p = hist[0]
        turns = [m * s_ for m in range(1, recovery + 1) for s_ in (1, -1)]
        pass_steps = int(round(pass_length / step)) if pass_length else 0
        run_start = None
        # image checks (see the docstring)
        check_dark = bool(dark_contrast) and max_dark
        check_iso = bool(max_unresolved)
        if check_dark or check_iso:
            lowbg, f = self._low_background()
            lh, lw = lowbg.shape
            img = self.img

            def contrast(q):
                xi, yi = int(q[0] + 0.5), int(q[1] + 0.5)      # q >= 0: rounding
                return float(img[yi, xi]) - float(lowbg[min(int(q[1] / f), lh - 1),
                                                        min(int(q[0] / f), lw - 1)])
            cons = [contrast(p)]
            dark_start, dark_px = None, 0.0
            dim_start, dim_px = None, 0.0
        check_clump = bool(clump_density) and bool(max_clump) and (check_dark or check_iso)
        if check_clump:
            n_clump = max(1, int(math.ceil(max_clump / step)))
            clump_start = None
            r_ = max(1, int(round(3 * self.wire_width)))
            yy_, xx_ = np.mgrid[-r_:r_ + 1, -r_:r_ + 1]
            # every other pixel of the disk is enough to measure its coverage
            in_disk = (xx_ ** 2 + yy_ ** 2 <= r_ * r_) & ((xx_ + yy_) % 2 == 0)
            cdy, cdx = yy_[in_disk], xx_[in_disk]

            def clumped(q, ref):
                xi, yi = int(round(q[0])), int(round(q[1]))
                ys = cdy + yi
                xs = cdx + xi
                ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
                thr = float(lowbg[min(int(q[1] / f), lh - 1), min(int(q[0] / f), lw - 1)]) \
                    + 0.5 * ref
                return float((img[ys[ok], xs[ok]] > thr).mean()) > clump_density
        if check_iso:
            n_iso = max(1, int(math.ceil(max_unresolved / step)))
            iso_start = None
            # lateral offsets where the dark background beside a wire is looked for
            side_d = np.arange(self.wire_width, 3 * self.wire_width + 1e-9, 0.5)
            n_side = len(side_d)
            side_d = np.concatenate([side_d, -side_d])

            def unresolved(q, phi, ref):
                xi, yi = int(round(q[0])), int(round(q[1]))
                rm = float(self.R_max[yi, xi])
                if max_isotropy is not None and rm > 0 \
                        and float(self.R_perp[yi, xi]) >= max_isotropy * rm:
                    return True
                thr = float(lowbg[min(int(q[1] / f), lh - 1), min(int(q[0] / f), lw - 1)]) \
                    + side_contrast * ref
                xs = np.clip(np.rint(q[0] - math.sin(phi) * side_d), 0, W - 1).astype(np.intp)
                ys = np.clip(np.rint(q[1] + math.cos(phi) * side_d), 0, H - 1).astype(np.intp)
                v = img[ys, xs]
                # bright on both sides: no dark background beside the wire
                return bool(v[:n_side].min() > thr and v[n_side:].min() > thr)
        for _ in range(max_steps):
            # heading prior: direction of the recent trace (momentum)
            if len(hist) > n_mem // 2 + 1:
                v = hist[-1] - hist[-1 - min(n_mem, len(hist) - 1)]
                prior = math.atan2(v[1], v[0])
                dphi = (phi - prior + np.pi) % (2 * np.pi) - np.pi
                phi = prior + min(max(dphi, -max_turn), max_turn)
            q, diff, resp = self._probe(p, phi, step, offs, window, low)
            jump, phi_used = 1, phi
            if resp < low and recovery:
                best = None
                for m in turns:
                    ph = phi + m * max_turn
                    q2, d2, r2 = self._probe(p, ph, step, offs, window, low)
                    # the orientation found must agree with the new heading
                    if r2 >= low and abs(d2) <= max_turn and (best is None or r2 > best[2]):
                        best = (q2, d2, r2, ph)
                if best is not None:
                    q, diff, resp, phi_used = best
            if resp < low:
                for jump in range(2, max_gap + 2):
                    q, diff, resp = self._probe(p, phi, step * jump, offs, window, low)
                    if resp >= low:
                        break
            if resp < low or not (0 <= q[0] <= W - 1 and 0 <= q[1] <= H - 1):
                return pts if run_start is None else pts[:run_start]
            if jump > 1:                            # fill the gap linearly
                for t in range(1, jump):
                    pts.append(p + (q - p) * t / jump)
                    if check_dark or check_iso:
                        cons.append(contrast(pts[-1]))
            if check_dark or check_iso:
                cons.append(contrast(q))
                # the wire's own contrast: its brighter part so far, so a
                # dim stretch does not lower the reference it is judged by
                if len(cons) < 8 or len(cons) % 8 == 0:
                    srt = sorted(cons[-80:])
                    ref = srt[(3 * (len(srt) - 1)) // 4]
            if check_dark:
                # gray level every 0.5 px from p to q (and the filled points):
                # a gap narrower than a step must not be skipped over
                seg = math.hypot(q[0] - p[0], q[1] - p[1])
                ns = max(1, int(math.ceil(seg / 0.5)))
                thr_d = dark_contrast * ref
                thr_m = dim_contrast * ref if dim_contrast else -np.inf
                dark, dim = [], []
                for m_ in range(1, ns + 1):
                    x_ = p[0] + (q[0] - p[0]) * m_ / ns
                    y_ = p[1] + (q[1] - p[1]) * m_ / ns
                    c_ = contrast((x_, y_))
                    dark.append(c_ < thr_d)
                    dim.append(c_ < thr_m)
                k0 = len(pts) - (jump - 1)          # index of the first new point
                for m_, v in enumerate(dim):
                    if v:
                        if dim_start is None:
                            dim_start = k0 + min(int(m_ * jump / ns), jump - 1)
                        dim_px += seg / ns
                    else:
                        dim_start, dim_px = None, 0.0
                if dim_start is not None and dim_px > max_dim:
                    cut = dim_start if run_start is None else min(dim_start, run_start)
                    return pts[:cut]
                for m_, v in enumerate(dark):
                    if v:
                        if dark_start is None:
                            # the new point after which the dark run begins
                            dark_start = k0 + min(int(m_ * jump / ns), jump - 1)
                        dark_px += seg / ns
                    else:
                        dark_start, dark_px = None, 0.0
                if dark_start is not None and dark_px >= max_dark:
                    cut = dark_start if run_start is None else min(dark_start, run_start)
                    return pts[:cut]
            if check_clump:
                if clumped(q, ref):
                    if clump_start is None:
                        clump_start = len(pts)
                    if len(pts) + 1 - clump_start > n_clump:
                        cut = clump_start if run_start is None else min(clump_start, run_start)
                        return pts[:cut]
                else:
                    clump_start = None
            if check_iso:
                if unresolved(q, phi_used + diff, ref):
                    if iso_start is None:
                        iso_start = len(pts)
                    if len(pts) + 1 - iso_start > n_iso:
                        cut = iso_start if run_start is None else min(iso_start, run_start)
                        return pts[:cut]
                else:
                    iso_start = None
            # Running along a wire already traced in this direction: either a
            # shallow-angle crossing (pass through it) or the same wire traced
            # twice (after ``pass_steps`` steps, drop the overlap and stop).
            xi, yi = int(round(q[0])), int(round(q[1]))
            if self._occupied(self._bin(phi_used + diff), xi, yi):
                if run_start is None:
                    run_start = len(pts)
                if len(pts) + 1 - run_start > pass_steps:
                    return pts[:run_start]
            else:
                run_start = None
            recovered = phi_used != phi
            phi = phi_used + min(max(diff, -max_turn), max_turn)
            p = q
            pts.append(p.copy())
            hist.append(p)
            if recovered:
                # after a sharp turn, the momentum restarts from the new heading
                hist = hist[-2:]
        return pts

    def _use_numba(self):
        """The compiled tracer is used when numba is installed, ``use_numba``
        is on and the scores of the whole image are kept as a single tile."""
        if _trace_numba is None or not getattr(self, "use_numba", True):
            return False
        H, W = self.img.shape
        return self._tile >= max(H, W)

    def _follow_numba(self, p, phi, low, step, max_turn, max_gap, search, max_steps,
                      window, memory, recovery, pass_length, dark_contrast, max_dark,
                      max_isotropy, max_unresolved, side_contrast, dim_contrast, max_dim,
                      clump_density, max_clump):
        """``_follow`` run by the numba-compiled loop (same result, faster)."""
        key = (step, search, memory, pass_length, dark_contrast, max_dark, max_unresolved,
               clump_density, max_clump)
        cached = getattr(self, "_nb_setup", None)
        if cached is None or cached[0] != key:
            # constants of the loop, the same for every call of a trace()
            w = self.wire_width
            offs = np.arange(-search, search + 1e-9, 0.25)
            penalty = 0.3 * np.abs(offs)
            memory = memory or 6 * w
            n_mem = max(1, int(round(memory / step)))
            pass_steps = int(round(pass_length / step)) if pass_length else 0
            check_dark = bool(dark_contrast) and bool(max_dark)
            check_iso = bool(max_unresolved)
            check_clump = bool(clump_density) and bool(max_clump) and (check_dark or check_iso)
            if check_dark or check_iso:
                lowbg, f = self._low_background()
            else:
                lowbg, f = np.zeros((1, 1), np.float32), 1
            if check_clump:
                n_clump = max(1, int(math.ceil(max_clump / step)))
                r_ = max(1, int(round(3 * w)))
                yy_, xx_ = np.mgrid[-r_:r_ + 1, -r_:r_ + 1]
                in_disk = (xx_ ** 2 + yy_ ** 2 <= r_ * r_) & ((xx_ + yy_) % 2 == 0)
                cdy = yy_[in_disk].astype(np.int64)
                cdx = xx_[in_disk].astype(np.int64)
            else:
                n_clump, cdy, cdx = 0, np.zeros(0, np.int64), np.zeros(0, np.int64)
            if check_iso:
                n_iso = max(1, int(math.ceil(max_unresolved / step)))
                side_d = np.arange(w, 3 * w + 1e-9, 0.5)
                n_side = len(side_d)
                side_d = np.concatenate([side_d, -side_d])
            else:
                n_iso, n_side, side_d = 0, 0, np.zeros(0)
            cached = (key, offs, penalty, n_mem, pass_steps, check_dark, check_iso, check_clump,
                      lowbg, f, n_clump, cdy, cdx, n_iso, side_d, n_side)
            self._nb_setup = cached
        (_, offs, penalty, n_mem, pass_steps, check_dark, check_iso, check_clump,
         lowbg, f, n_clump, cdy, cdx, n_iso, side_d, n_side) = cached
        self._offs_penalty = penalty
        R = self._get_tile(0, 0).view(np.uint16)
        pts = _trace_numba.follow(
            R, _trace_numba.F16, self.R_max.view(np.uint16), self.R_perp.view(np.uint16),
            self.img, lowbg, int(f), self.occupancy, int(self.n_orientations),
            float(p[0]), float(p[1]), float(phi), float(low), float(step), float(max_turn),
            int(max_gap), int(max_steps), int(window), int(n_mem), int(recovery),
            int(pass_steps), offs, penalty, check_dark, check_iso, check_clump,
            float(dark_contrast or 0.0), float(max_dark or 0.0), float(dim_contrast or 0.0),
            float(max_dim) if max_dim is not None else np.inf,
            max_isotropy is not None, float(max_isotropy or 0.0), int(n_iso),
            float(side_contrast), side_d, int(n_side), int(n_clump), cdy, cdx,
            float(clump_density or 0.0))
        return list(pts)

    def trace(self, seed_threshold=None, low_threshold=None, step=1.5, max_turn_deg=4,
              max_gap=1, search=0.5, window=1, memory=None, recovery=2, smooth=5, pass_length=None,
              min_length=None, max_length=20000, max_isotropy=0.5, min_continuity=0.6,
              dark_contrast=0.4, max_dark=None, max_unresolved=None, side_contrast=0.5,
              dim_contrast=0.65, max_dim=None, clump_density=0.6, max_clump=None):
        """
        Trace every wire. Thresholds are in gray levels of wire contrast;
        by default they adapt to the noise of the image (seed: max(10, 6 noise),
        continuation: max(5, 3 noise)). ``max_turn_deg`` (per step of
        ``step`` px) limits the curvature a wire can have: 4 deg per 1.5 px is
        a radius of ~21 px.

        The tracer stops at a dark gap of ``max_dark`` px (default
        max(1.5, width / 2)) whose gray level is below ``dark_contrast`` x the
        wire's contrast, and inside clumps where the image does not resolve
        the wire (no dark background on either side, i.e. both sides brighter
        than ``side_contrast`` x the wire's contrast, or
        ``R_perp / R_max >= max_isotropy``) for more than
        ``max_unresolved`` px (default 2 x width). ``dark_contrast=0`` or
        ``max_unresolved=0`` turn these checks off. It also stops where it
        would go on for more than ``max_dim`` px (default 5 x width) along a
        wire dimmer than ``dim_contrast`` x its own (``dim_contrast=0``
        turns this off): a wire that ends on a dimmer one does not continue
        on it. And it stops after ``max_clump`` px (default 5 x width) in a
        clump, where more than ``clump_density`` of the area within 3 widths
        is covered by wires (``clump_density=0`` turns this off).
        """
        if not hasattr(self, "R_max"):
            self.orientation_scores()
        w = self.wire_width
        high = seed_threshold if seed_threshold is not None else max(10.0, 6 * self.noise)
        low = low_threshold if low_threshold is not None else max(5.0, 3 * self.noise)
        self.seed_threshold, self.low_threshold = high, low
        min_length = min_length if min_length is not None else 4 * w
        K = self.n_orientations
        H, W = self.img.shape
        # one bit per orientation layer: "a wire already runs here, this way"
        self.occupancy = np.zeros((H, W), np.uint16 if K <= 16 else np.uint32)
        self._nb_setup = None           # constants of the compiled tracer
        occ_r = max(1, int(round(0.6 * w)))

        # seeds: local maxima of the best response above the seed threshold
        Rmax = self.R_max
        Rperp = self.R_perp
        ys, xs, vs = [], [], []
        band = 512
        k3 = np.ones((3, 3), np.uint8)
        for r0 in range(0, H, band):
            a, b = max(r0 - 1, 0), min(r0 + band + 1, H)
            blk = Rmax[a:b].astype(np.float32)
            pk = (blk >= high) & (blk == cv2.dilate(blk, k3))
            pk &= Rperp[a:b].astype(np.float32) <= max_isotropy * blk
            if self._cont is not None:
                bgb = self._bg[a:b].astype(np.float32)
                cb = self.img[a:b].astype(np.float32) - bgb
                ob = self._cont[a:b].astype(np.float32) - bgb
                pk &= ob >= min_continuity * cb
            pk[:r0 - a] = False
            pk[min(r0 + band, H) - a:] = False
            y, x = np.nonzero(pk)
            ys.append(y + a)
            xs.append(x)
            vs.append(blk[y, x])
        ys, xs, vs = np.concatenate(ys), np.concatenate(xs), np.concatenate(vs)
        order = np.argsort(-vs, kind="stable")
        max_steps = int(max_length / step)
        max_turn = np.deg2rad(max_turn_deg)
        wires = []
        n_seeds = len(order)
        self._report("Tracing wires", 0.0, f"{n_seeds} starting points", force=True)
        # Progress: the time goes into following wires, not into the seeds that
        # fall on a wire already traced (skipped at once). So the work done is
        # the number of traces, and the work left is the remaining seeds times
        # the share of them traced over the last ~20000 seeds.
        from collections import deque
        n_traced, last_frac = 0, 0.0
        recent = deque([(0, 0)])
        for n_done, idx in enumerate(order):
            if n_done % 200 == 0 and self.progress is not None:
                recent.append((n_done, n_traced))
                while len(recent) > 2 and n_done - recent[1][0] >= 20000:
                    recent.popleft()
                n0, k0 = recent[0]
                if n_done - n0 >= 1000:
                    hit = (n_traced - k0) / (n_done - n0)
                    left = hit * (n_seeds - n_done)
                    frac = n_traced / (n_traced + left) if n_traced + left > 0 else 1.0
                else:
                    frac = n_done / max(n_seeds, 1)
                last_frac = max(last_frac, frac)        # never go backwards
                self._report("Tracing wires", last_frac,
                             f"{len(wires)} wires so far, starting point {n_done} of {n_seeds}")
            y, x = ys[idx], xs[idx]
            k = int(self.R_arg[y, x])
            if self._occupied(k, x, y):
                continue
            n_traced += 1
            phi = self.thetas[k]
            p0 = np.array([x, y], float)
            args = (low, step, max_turn, max_gap, search, max_steps, window, memory, recovery,
                    pass_length if pass_length is not None else 10 * w,
                    dark_contrast, max_dark if max_dark is not None else max(1.5, 0.5 * w),
                    max_isotropy,
                    max_unresolved if max_unresolved is not None else 2 * w, side_contrast,
                    dim_contrast, max_dim if max_dim is not None else 5 * w,
                    clump_density, max_clump if max_clump is not None else 5 * w)
            fwd = self._follow(p0, phi, *args)
            bwd = self._follow(p0, phi + np.pi, *args)
            pts = np.array(bwd[::-1] + [p0] + fwd)
            if smooth and len(pts) > smooth:
                pts = smooth_polyline(pts, smooth)
            # Mark the wire as traced, in the orientation layers it occupies,
            # even if it is short (so its seeds are not traced again)
            self._mark(pts, occ_r)
            if len(pts) >= 2 and polyline_length(pts) >= 0.5 * min_length \
                    and self._isotropy(pts) <= max_isotropy \
                    and self._continuity(pts) >= min_continuity:
                wires.append(pts)
        self.raw_wires = wires
        self.wires = [w_ for w_ in wires]
        self.min_length = min_length
        return wires

    def _continuity(self, pts):
        """Median fraction of the contrast along a trace that survives the line opening."""
        if self._cont is None:
            return 1.0
        H, W = self.img.shape
        P = np.round(np.asarray(pts)).astype(int)
        xi, yi = np.clip(P[:, 0], 0, W - 1), np.clip(P[:, 1], 0, H - 1)
        bg = self._bg[yi, xi].astype(np.float32)
        c = self.img[yi, xi].astype(np.float32) - bg
        o = self._cont[yi, xi].astype(np.float32) - bg
        ok = c > 3
        if not ok.any():
            return 0.0
        return float(np.median(np.clip(o[ok] / c[ok], 0, 1)))

    def _isotropy(self, pts):
        """Median of R_perp / R_max along a trace: ~0 for a wire, ~1 for spots."""
        H, W = self.img.shape
        P = np.round(np.asarray(pts)).astype(int)
        xi, yi = np.clip(P[:, 0], 0, W - 1), np.clip(P[:, 1], 0, H - 1)
        rm = self.R_max[yi, xi].astype(np.float32)
        rp = self.R_perp[yi, xi].astype(np.float32)
        return float(np.median(rp / np.maximum(rm, 1e-3)))

    def _mark(self, pts, radius):
        """Set the occupancy bits along a traced wire (its layer and the two next)."""
        K = self.n_orientations
        H, W = self.img.shape
        pts = np.asarray(pts, float)
        if len(pts) < 2:
            pts = np.vstack([pts, pts])
        lo = np.maximum(np.floor(pts.min(0)).astype(int) - radius - 1, 0)
        hi = np.minimum(np.ceil(pts.max(0)).astype(int) + radius + 2, [W, H])
        seg = np.diff(pts, axis=0)
        ang = np.arctan2(seg[:, 1], seg[:, 0])
        if not np.any(seg):
            bins = np.array([int(self.R_arg[int(pts[0, 1]), int(pts[0, 0])])])
        else:
            bins = np.round((ang % np.pi) / (np.pi / K)).astype(int) % K
        P = np.round(pts - lo).astype(np.int32)
        canvas = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
        region = self.occupancy[lo[1]:hi[1], lo[0]:hi[0]]
        dtype = self.occupancy.dtype.type
        for b in np.unique(bins):
            canvas[:] = 0
            sel = np.flatnonzero(bins == b)
            lines = [P[[i, i + 1]].reshape(-1, 1, 2) for i in sel]
            cv2.polylines(canvas, lines, False, 1, thickness=2 * radius + 1)
            on = canvas.astype(bool)
            for db in (-1, 0, 1):
                region[on] |= dtype(1 << ((b + db) % K))

    # ---------------------------------------------------------------- 3. joining
    def join(self, max_distance=None, max_angle_deg=15, dark_contrast=0.4, max_dark=None,
             min_brightness_ratio=0.6):
        """
        Join pieces of the same wire: two ends closer than ``max_distance``
        (default 3 x width) whose directions continue smoothly (each within
        ``max_angle_deg`` of the line joining them) are merged, unless the
        image between them shows a dark gap: a run of at least ``max_dark``
        px (default max(1.5, width / 2)) darker than ``dark_contrast`` x the
        contrast of the two pieces, or the two pieces differ in brightness
        (the dimmer one below ``min_brightness_ratio`` x the brighter one).
        Then drops wires shorter than ``min_length``.
        """
        w = self.wire_width
        max_distance = max_distance if max_distance is not None else 3 * w
        max_dark = max_dark if max_dark is not None else max(1.5, 0.5 * w)
        cos_max = np.cos(np.deg2rad(max_angle_deg))
        wires = [np.asarray(p, float) for p in self.wires]
        check_dark = bool(dark_contrast) and max_dark > 0 and len(wires) > 1
        if check_dark:
            low, f = self._low_background()
            lh, lw = low.shape
            H, W = self.img.shape

            def contrast(q):
                xs = np.clip(np.rint(q[:, 0]), 0, W - 1).astype(np.intp)
                ys = np.clip(np.rint(q[:, 1]), 0, H - 1).astype(np.intp)
                return self.img[ys, xs].astype(np.float32) - low[
                    np.minimum((ys / f).astype(np.intp), lh - 1),
                    np.minimum((xs / f).astype(np.intp), lw - 1)]

            ref_cache = {}

            def end_ref(p, e):
                """Contrast of a piece near one end (its brighter part)."""
                hit = ref_cache.get((id(p), e))
                if hit is not None and hit[0] is p:
                    return hit[1]
                s = resample_polyline(p if e == 1 else p[::-1], 1.0)
                v = float(np.percentile(contrast(s[-max(int(10 * w), 8):]), 75))
                ref_cache[(id(p), e)] = (p, v)
                return v

            def bridged_dark(pa, pb, ref):
                """True when the straight bridge pa -> pb crosses a dark gap."""
                d = float(np.hypot(*(pb - pa)))
                if d < max_dark:
                    return False
                n = int(np.ceil(d / 0.5))
                q = pa + (pb - pa) * (np.arange(n + 1) / n)[:, None]
                dark = contrast(q) < dark_contrast * ref
                run = best = 0
                for v in dark:
                    run = run + 1 if v else 0
                    best = max(best, run)
                return best * d / n >= max_dark
        # the tangents of the pieces not merged in a round do not change
        tan_cache = {}

        def tangent(p, e):
            hit = tan_cache.get((id(p), e))
            if hit is None or hit[0] is not p:
                hit = (p, _end_tangent(p, e))
                tan_cache[(id(p), e)] = hit
            return hit[1]

        changed = True
        while changed:
            changed = False
            ends = []                                 # (wire, end, point, outward tangent)
            for i, p in enumerate(wires):
                for e in (0, 1):
                    ends.append((i, e, p[0] if e == 0 else p[-1], tangent(p, e)))
            if len(ends) < 2:
                break
            pts = np.array([e[2] for e in ends])
            tree = cKDTree(pts)
            cands = []
            for a, b in tree.query_pairs(max_distance):
                ia, ea, pa, ta = ends[a]
                ib, eb, pb, tb = ends[b]
                if ia == ib:
                    continue
                # the two outward tangents must point at each other
                if np.dot(ta, -tb) < cos_max:
                    continue
                v = pb - pa
                dist = np.hypot(*v)
                if dist > 1.0:
                    v = v / dist
                    if np.dot(ta, v) < cos_max or np.dot(tb, -v) < cos_max:
                        continue
                if check_dark:
                    ra, rb = end_ref(wires[ia], ea), end_ref(wires[ib], eb)
                    ref = min(ra, rb)
                    if ref < min_brightness_ratio * max(ra, rb):
                        continue                # two wires of different brightness
                    if ref > 0 and bridged_dark(pa, pb, ref):
                        continue
                ang = np.arccos(np.clip(np.dot(ta, -tb), -1, 1))
                cands.append((dist / max_distance + ang / np.deg2rad(max_angle_deg), a, b))
            cands.sort()
            used = set()
            merged = {}
            for _, a, b in cands:
                ia, ea = ends[a][:2]
                ib, eb = ends[b][:2]
                if a in used or b in used:
                    continue
                if ia in merged or ib in merged:     # one merge per wire per round
                    continue
                pa = wires[ia] if ea == 1 else wires[ia][::-1]   # ends at the joint
                pb = wires[ib] if eb == 0 else wires[ib][::-1]   # starts at the joint
                merged[ia] = merged[ib] = np.vstack([pa, pb])
                used.update((a, b))
            if merged:
                changed = True
                new = []
                done = set()
                for i, p in enumerate(wires):
                    if i in merged:
                        key = id(merged[i])
                        if key not in done:
                            new.append(merged[i])
                            done.add(key)
                    else:
                        new.append(p)
                wires = new
        self.wires = [p for p in wires if polyline_length(p) >= self.min_length]
        return self.wires

    def _low_background(self):
        """
        Level of the dark background around every pixel: the darkest value
        (of the slightly smoothed image) within ~5 wire widths, smoothed.
        Unlike a grayscale opening it does not rise inside bundles of wires,
        where the gaps between them are still dark. Kept at a reduced
        resolution (``self._lowbg``, ``self._lowbg_f``).
        """
        if getattr(self, "_lowbg", None) is not None:
            return self._lowbg, self._lowbg_f
        w = self.wire_width
        f = max(1, int(w // 1.5))
        img = self.img.astype(np.float32)
        H, W = img.shape
        small = cv2.resize(img, (max(1, W // f), max(1, H // f)), interpolation=cv2.INTER_AREA) \
            if f > 1 else img
        small = cv2.GaussianBlur(small, (0, 0), 1.0)
        r = max(2, int(np.ceil(5 * w / f)))
        low = cv2.erode(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
        low = cv2.GaussianBlur(low, (0, 0), r / 2)
        self._lowbg, self._lowbg_f = low, f
        return low, f

    def _contrast_sampler(self, pts, margin):
        """
        Around the points ``pts``: a function ``f(q) -> (gray, background)``
        that samples (bilinear) the image and the dark background level
        (``_low_background``) at float positions. Unlike the ridge response,
        the image does not leak along a wire past its tip or across a gap.
        """
        H, W = self.img.shape
        m = int(np.ceil(margin)) + 3
        x0, y0 = max(int(pts[:, 0].min()) - m, 0), max(int(pts[:, 1].min()) - m, 0)
        x1, y1 = min(int(pts[:, 0].max()) + m + 1, W), min(int(pts[:, 1].max()) + m + 1, H)
        sub = self.img[y0:y1, x0:x1].astype(np.float32)
        low, f = self._low_background()
        h, w_ = sub.shape
        lh, lw = low.shape

        def bil(a, x, y):
            hh, ww = a.shape
            x = np.clip(x, 0, max(ww - 1.001, 0))
            y = np.clip(y, 0, max(hh - 1.001, 0))
            xi = np.minimum(x.astype(int), max(ww - 2, 0))
            yi = np.minimum(y.astype(int), max(hh - 2, 0))
            fx, fy = x - xi, y - yi
            xj, yj = np.minimum(xi + 1, ww - 1), np.minimum(yi + 1, hh - 1)
            return ((a[yi, xi] * (1 - fx) + a[yi, xj] * fx) * (1 - fy)
                    + (a[yj, xi] * (1 - fx) + a[yj, xj] * fx) * fy)

        def sample(q):
            q = np.atleast_2d(q)
            return (bil(sub, q[:, 0] - x0, q[:, 1] - y0),
                    bil(low, (q[:, 0] + 0.5) / f - 0.5, (q[:, 1] + 0.5) / f - 0.5))
        return sample

    # ------------------------------------------------------ worker processes
    n_jobs = None               # processes for the work done wire by wire (None: CPUs, <= 8)
    parallel_min_wires = 10000  # fewer wires than this: everything in this process

    def _ctx(self):
        low, f = self._low_background()
        return {"img": self.img, "low": low, "f": f}

    def _n_workers(self):
        n = self.n_jobs if self.n_jobs is not None else min(os.cpu_count() or 1, 8)
        return max(1, int(n))

    def _map_chunks(self, name, items, params, n_items=None):
        """
        ``_CHUNK_FUNCS[name](ctx, chunk, params)`` over chunks of ``items``;
        returns the concatenated results, in order. With many wires the
        chunks go to a pool of worker processes (kept until ``close_pool``),
        otherwise (or if the pool fails) they run here: same result.
        """
        items = list(items)
        n_items = len(items) if n_items is None else n_items
        n = self._n_workers()
        pool = None
        if n > 1 and n_items >= self.parallel_min_wires and len(items) > 1:
            pool = self._get_pool(n)
        if pool is not None:
            size = max(1, -(-len(items) // (4 * n)))
            tasks = [(name, items[k:k + size], params) for k in range(0, len(items), size)]
            try:
                with _without_main_module():     # the workers start on submit
                    results = pool.map(_worker_run, tasks)
                out = list(itertools.chain.from_iterable(results))
                if not self.__dict__.get("_pool_session"):
                    self.close_pool()          # outside complete_analysis: do not linger
                return out
            except Exception as exc:              # e.g. a worker could not start
                print(f"pics2graph: worker processes failed ({exc!r}); "
                      "continuing in a single process.")
                self.close_pool()
                self.n_jobs = 1
        return _CHUNK_FUNCS[name](self._ctx(), items, params)

    def _get_pool(self, n):
        pool = self.__dict__.get("_pool")
        if pool is not None and self.__dict__.get("_pool_key") == (id(self.img), n):
            return pool
        self.close_pool()
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            ctx = self._ctx()
            # "spawn" also on Linux: safe when called from a GUI thread
            pool = ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"),
                                       initializer=_worker_init,
                                       initargs=(ctx["img"], ctx["low"], ctx["f"]))
        except Exception as exc:
            print(f"pics2graph: cannot start worker processes ({exc!r}).")
            return None
        self._pool, self._pool_key = pool, (id(self.img), n)
        return pool

    def close_pool(self):
        """Stop the worker processes (they are started again when needed)."""
        pool = self.__dict__.pop("_pool", None)
        self.__dict__.pop("_pool_key", None)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def _sample_image(self, q):
        """
        ``(gray, background)`` at the float positions ``q`` (N x 2), sampled
        like ``_contrast_sampler`` but on the whole image, so the points of
        all the wires are sampled in one call.
        """
        return _ctx_sample(self._ctx(), q)

    def _sample_wires(self, samples):
        """``_sample_image`` of a list of point arrays: list of (gray, bg)."""
        return _ctx_sample_list(self._ctx(), samples)

    def split_at_gaps(self, min_contrast=0.4, gap=None):
        """
        Cut the wires where the image shows no wire: a stretch of at least
        ``gap`` px (default max(1.5, width / 2)) whose gray level is less than
        ``min_contrast`` x the wire's own contrast above the local background.

        The ridge filters are elongated and the tracer bridges short dim
        stretches (``max_gap``), and joining links aligned pieces, so a trace
        can run on from one wire to another across a dark gap. Each piece
        becomes a wire of its own; pieces shorter than ``min_length`` are
        dropped. Returns the number of cuts (also ``self.n_split``).
        """
        w = self.wire_width
        gap = gap if gap is not None else max(1.5, 0.5 * w)
        ds = 0.5
        n_gap = max(1, int(round(gap / ds)))
        min_len = getattr(self, "min_length", 0) or 0
        out, cuts = [], 0
        wires = [np.asarray(p, float) for p in self.wires]
        self._report("Closing gaps at wire ends", 0.0, f"checking {len(wires)} wires")
        for p, (pieces, interior) in zip(wires, self._map_chunks(
                "split", wires, (ds, n_gap, min_len, min_contrast))):
            if pieces is None:
                out.append(p)
            else:
                cuts += interior
                out.extend(pieces)
        self.wires = out
        self.n_split = cuts
        self._wires_changed()
        return cuts

    def extend_ends(self, max_extension=None, min_contrast=0.5, max_trim=None, gap=1.5):
        """
        Fix the wire ends with the image itself, not the ridge response (the
        elongated filters keep responding a few px past a real tip and across
        short dark gaps, so the traces tend to overshoot).

        1. **Trim.** Near each end (within ``max_trim`` px, default
           max(6, 3 x width)), the wire is cut where the image goes dark: a run
           of at least ``gap`` px whose contrast is below ``min_contrast`` x
           the wire's own (median) contrast. Ends near an electrode, an
           excluded area or a mosaic margin are not trimmed.
        2. **Extend.** The tracer also stops a few px short of a junction,
           where the other wire distorts the ridge profile. From every end
           that does not touch another wire, walk straight ahead for at most
           ``max_extension`` px (default 3 x width) while the image stays
           bright (same contrast criterion, gaps shorter than ``gap`` px
           allowed). If another wire is reached, the end is extended up to it.

        Returns the number of ends extended (``self.n_trimmed`` keeps the
        number of ends trimmed).
        """
        w = self.wire_width
        max_ext = max_extension if max_extension is not None else 3 * w
        max_trim = max_trim if max_trim is not None else max(6.0, 3 * w)
        reach = getattr(self, "contact_distance", None) or 0.8 * w
        ds = 0.5
        n_gap = max(1, int(round(gap / ds)))
        self._extended_ends = [(False, False)] * len(self.wires)
        self.n_extended = self.n_trimmed = 0
        if not self.wires:
            return 0
        H, W = self.img.shape
        inside = getattr(self, "_inside", None)
        if inside is not None and inside.any():
            rr = int(round(5 + w + max_trim))
            protect = cv2.dilate(inside.astype(np.uint8),
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1,) * 2)) > 0
        else:
            protect = None

        def protected(q):
            if protect is None:
                return False
            return bool(protect[min(max(int(round(q[1])), 0), H - 1),
                                min(max(int(round(q[0])), 0), W - 1)])

        # 1. trim
        n_w = len(self.wires)
        wires, refs = [], []
        src = [np.asarray(p, float) for p in self.wires]
        self._report("Closing gaps at wire ends", 0.0, f"trimming {n_w} wires")
        trimmed = self._map_chunks("trim", src, (ds, n_gap, max_trim, min_contrast))
        for p, (ref, bends, s0, s1, ns, (ca, cb), s) in zip(src, trimmed):
            refs.append((ref, bends))
            a = ca if ca is not None and not protected(s0) else 0
            b = cb if cb is not None and not protected(s1) else ns - 1
            if a > 0 or b < ns - 1:
                self.n_trimmed += (a > 0) + (b < ns - 1)
                wires.append(s[a:b + 1])
            else:
                wires.append(p)
        self.wires = wires
        if len(wires) < 2:
            return 0

        # 2. extend (all the ends at once, one step ahead at a time; the same
        # walk as one end after the other)
        self._report("Closing gaps at wire ends", 0.5, f"extending {n_w} wires")
        samples = [resample_polyline(p, 1.0) for p in wires]
        P = np.vstack(samples)
        O = np.concatenate([np.full(len(s), i) for i, s in enumerate(samples)])
        tree = cKDTree(P)
        steps = np.arange(ds, max_ext + 1e-9, ds)

        def touches(points, owners):
            """Is another wire within ``reach`` of each point?"""
            near = tree.query_ball_point(points, reach)
            lens = np.fromiter(map(len, near), np.intp, len(near))
            idx = np.fromiter(itertools.chain.from_iterable(near), np.intp, int(lens.sum()))
            q = np.repeat(np.arange(len(near)), lens)
            other = O[idx] != np.repeat(owners, lens)
            return np.bincount(q[other], minlength=len(near)) > 0

        def walk(ends):
            """For ends (wire, end, point, tangent, thr): the point reached
            on another wire, or None."""
            m = len(ends)
            hits = [None] * m
            if not m:
                return hits
            own = np.array([i for i, _, _, _, _ in ends])
            Q = np.stack([end + steps[:, None] * t for _, _, end, t, _ in ends])
            thr = np.array([th for _, _, _, _, th in ends])
            ok = (Q[..., 0] >= 0) & (Q[..., 0] <= W - 1) & (Q[..., 1] >= 0) & (Q[..., 1] <= H - 1)
            c = self._sample_image(Q.reshape(-1, 2))[0].reshape(m, len(steps))
            run = np.zeros(m, int)
            active = np.ones(m, bool)
            for k in range(len(steps)):
                active &= ok[:, k]
                run = np.where(c[:, k] < thr, run + 1, 0)
                active &= run < n_gap
                sel = np.flatnonzero(active)
                if not len(sel):
                    break
                t_ = touches(Q[sel, k], own[sel])
                for j in sel[t_]:
                    hits[j] = Q[j, k]
                active[sel[t_]] = False
            return hits

        cand = [i for i in range(len(wires)) if refs[i][0] > 0]
        E = np.array([wires[i][0] if e == 0 else wires[i][-1] for i in cand for e in (0, 1)]) \
            if cand else np.zeros((0, 2))
        touching = touches(E, np.repeat(cand, 2)) if cand else np.zeros(0, bool)
        ends = []
        for n_, i in enumerate(cand):
            ref, bends = refs[i]
            for e in (0, 1):
                if not touching[2 * n_ + e]:
                    p = wires[i]
                    ends.append((i, e, p[0] if e == 0 else p[-1], _end_tangent(p, e),
                                 bends[e] + min_contrast * ref))
        hits = dict(((i, e), h) for (i, e, _, _, _), h in zip(ends, walk(ends)))
        # an end 1 walked from a wire already extended at its end 0: its
        # tangent may change on a very short wire, so it is walked again
        redo = [k for k, (i, e, _, _, _) in enumerate(ends)
                if e == 1 and hits.get((i, 0)) is not None]
        if redo:
            again = []
            for k in redo:
                i, e, end, _, th = ends[k]
                p = np.vstack([hits[(i, 0)], wires[i]])
                again.append((i, 1, end, _end_tangent(p, 1), th))
            for (i, e, _, _, _), h in zip(again, walk(again)):
                hits[(i, e)] = h
        new_wires, flags = [], []
        for i, p in enumerate(wires):
            ext = [False, False]
            for e in (0, 1):
                hit = hits.get((i, e))
                if hit is not None:
                    p = np.vstack([hit, p]) if e == 0 else np.vstack([p, hit])
                    ext[e] = True
                    self.n_extended += 1
            new_wires.append(p)
            flags.append(tuple(ext))
        self.wires = new_wires
        self._extended_ends = flags
        return self.n_extended

    # -------------------------------------------------------------- 4. contacts
    def find_contacts(self, contact_distance=None, end_tolerance=None):
        """
        ``self.contacts``: list of (i, j, x, y) for every pair of wires in
        contact, and ``self.electrode_contacts``: list of ("Vin"/"Vout", i, x, y).
        """
        self._wires_changed()
        return self._find_contacts(contact_distance, end_tolerance)

    def _find_contacts(self, contact_distance=None, end_tolerance=None):
        """
        ``self.contacts``: list of (i, j, x, y) for every pair of wires in
        contact, and ``self.electrode_contacts``: list of ("Vin"/"Vout", i, x, y).
        """
        w = self.wire_width
        cd = contact_distance if contact_distance is not None else 0.8 * w
        et = end_tolerance if end_tolerance is not None else 1.5 * w
        self.contact_distance, self.end_tolerance = cd, et
        samples = [self._dense(p) for p in self.wires]
        if not samples:
            self.contacts, self.electrode_contacts = [], []
            return []
        P = np.vstack(samples)
        O = np.repeat(np.arange(len(samples)), [len(s) for s in samples])
        tree = cKDTree(P)
        # candidate contacts (wire i, wire j, distance, point); for each pair
        # of wires the closest one is kept (the first one on ties)
        cand_i, cand_j, cand_d, cand_xy = [], [], [], []
        pairs = tree.query_pairs(cd, output_type="ndarray")
        if len(pairs):
            pairs = pairs[O[pairs[:, 0]] != O[pairs[:, 1]]]
            cand_i.append(O[pairs[:, 0]])
            cand_j.append(O[pairs[:, 1]])
            cand_d.append(np.hypot(*(P[pairs[:, 0]] - P[pairs[:, 1]]).T))
            cand_xy.append((P[pairs[:, 0]] + P[pairs[:, 1]]) / 2)
        # a wire ending on (or just short of) another one
        E = np.array([e for s in samples for e in (s[0], s[-1])])
        EO = np.repeat(np.arange(len(samples)), 2)
        near = tree.query_ball_point(E, et, return_sorted=True)
        nb = np.array([len(n) for n in near])
        if nb.sum():
            b = np.concatenate([np.asarray(n, np.intp) for n in near])
            e_of = np.repeat(np.arange(len(E)), nb)
            keep = O[b] != EO[e_of]
            b, e_of = b[keep], e_of[keep]
            cand_i.append(EO[e_of])
            cand_j.append(O[b])
            cand_d.append(np.array([np.hypot(*v) for v in P[b] - E[e_of]]).reshape(-1))
            cand_xy.append((P[b] + E[e_of]) / 2)
        self.contacts = []
        if cand_i:
            ci, cj = np.concatenate(cand_i), np.concatenate(cand_j)
            cdist, cxy = np.concatenate(cand_d), np.concatenate(cand_xy)
            lo, hi = np.minimum(ci, cj), np.maximum(ci, cj)
            code = lo.astype(np.int64) * len(samples) + hi
            order = np.lexsort((np.arange(len(code)), cdist, code))
            first = order[np.r_[True, code[order][1:] != code[order][:-1]]]
            self.contacts = [(int(lo[k]), int(hi[k]), float(cxy[k, 0]), float(cxy[k, 1]))
                             for k in first]

        self.electrode_contacts = []
        if self.has_electrodes:
            r = int(round(5 + w))
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
            for name, m in (("Vin", self.electrode_mask1), ("Vout", self.electrode_mask2)):
                dil = cv2.dilate(m.astype(np.uint8), ker) > 0
                H, W = dil.shape
                xi = np.clip(np.round(P[:, 0]).astype(int), 0, W - 1)
                yi = np.clip(np.round(P[:, 1]).astype(int), 0, H - 1)
                hit = np.flatnonzero(dil[yi, xi])
                wires_hit, start, count = np.unique(O[hit], return_index=True,
                                                    return_counts=True)
                for i, a, n in zip(wires_hit, start, count):
                    x, y = P[hit[a + n // 2]]
                    self.electrode_contacts.append((name, int(i), float(x), float(y)))
        return self.contacts

    # ------------------------------------------------------------ measurements
    def measure_wires(self, step=2.0, pixel_size=None):
        """
        Length, width and truncation of every wire, in ``self.measurements``
        (one dict per wire, same order as ``self.wires``).

        * ``length``: along the center line, in px (and ``length_um`` with
          ``pixel_size`` in micrometers per px).
        * ``width``: full width at half maximum of the intensity profile
          across the wire, in px (median along the wire, leaving out the
          places where another wire is closer than 2 widths: crossings would
          inflate it). NaN when it cannot be measured. In optical images of
          nanowires thinner than the resolution this is the width of the
          blurred image of the wire, not its diameter.
        * ``truncated``: an end lies at the image border, on an electrode, an
          excluded area or an empty mosaic margin, so the wire may continue
          beyond what is seen and ``length`` is only a lower bound. A wire
          split in pieces by the tracer is not flagged.
        """
        from scipy.ndimage import map_coordinates
        w = self.wire_width
        H, W = self.img.shape
        img = self.img.astype(np.float32)
        # areas where a wire cannot be followed
        blocked = np.zeros((H, W), bool)
        for m in (getattr(self, "electrode_mask1", None), getattr(self, "electrode_mask2", None),
                  self.exclude_mask, getattr(self, "margin_mask", None)):
            if m is not None:
                blocked |= m
        r = int(round(2 * w)) + 1
        if blocked.any():
            blocked = cv2.dilate(blocked.astype(np.uint8),
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
        border = 2 * w
        # samples along every wire
        samples = [resample_polyline(p, step) for p in self.wires]
        owner = np.concatenate([np.full(len(s_), i) for i, s_ in enumerate(samples)]) \
            if samples else np.zeros(0, int)
        P = np.vstack(samples) if samples else np.zeros((0, 2))
        T = np.vstack([np.gradient(s_, axis=0) if len(s_) > 1 else np.array([[1.0, 0.0]])
                       for s_ in samples]) if samples else np.zeros((0, 2))
        T /= np.maximum(np.hypot(T[:, 0], T[:, 1]), 1e-9)[:, None]
        widths = np.full(len(P), np.nan)
        if len(P):
            # skip samples with another wire nearby
            dense = [self._dense(p) for p in self.wires]
            D = np.vstack(dense)
            DO = np.concatenate([np.full(len(d), i) for i, d in enumerate(dense)])
            tree = cKDTree(D)
            _, idx = tree.query(P, k=12, distance_upper_bound=2 * w)
            valid = idx < len(D)
            others = valid & (DO[np.minimum(idx, len(D) - 1)] != owner[:, None])
            alone = ~others.any(axis=1)
            # profiles across the wire, by chunks of samples (the arrays
            # are samples x profile points: GBs at once on a large mosaic)
            half = int(np.ceil(3 * w + 3))
            t = np.arange(-half, half + 1e-9, 0.25)
            chunk = max(1, 2 ** 22 // len(t))
            for c0_ in range(0, len(P), chunk):
                sl = slice(c0_, c0_ + chunk)
                N = np.c_[-T[sl, 1], T[sl, 0]]
                X = P[sl, 0:1] + t[None] * N[:, 0:1]
                Y = P[sl, 1:2] + t[None] * N[:, 1:2]
                prof = map_coordinates(img, [Y.ravel(), X.ravel()], order=1,
                                       mode="nearest").reshape(X.shape)
                c0 = len(t) // 2
                k = max(1, int(round(0.5 / 0.25)))          # peak within +-0.5 px
                win = prof[:, c0 - k:c0 + k + 1]
                ip = c0 - k + win.argmax(1)
                peak = prof[np.arange(len(prof)), ip]
                nb = max(4, len(t) // 8)
                bl = np.sort(prof[:, :nb * 2], axis=1)[:, :nb].mean(1)
                br = np.sort(prof[:, -nb * 2:], axis=1)[:, :nb].mean(1)
                hl, hr = (peak + bl) / 2, (peak + br) / 2
                cols = np.arange(len(t))[None]
                below_l = (prof < hl[:, None]) & (cols < ip[:, None])
                below_r = (prof < hr[:, None]) & (cols > ip[:, None])
                okl, okr = below_l.any(1), below_r.any(1)
                jl = np.where(okl, len(t) - 1 - below_l[:, ::-1].argmax(1), 0)
                jr = np.where(okr, below_r.argmax(1), 0)
                rows = np.arange(len(prof))
                pl0, pl1 = prof[rows, jl], prof[rows, np.minimum(jl + 1, len(t) - 1)]
                pr0, pr1 = prof[rows, np.maximum(jr - 1, 0)], prof[rows, jr]
                xl = t[jl] + (hl - pl0) / np.where(pl1 != pl0, pl1 - pl0, 1) * 0.25
                xr = t[np.maximum(jr - 1, 0)] + (pr0 - hr) / np.where(pr0 != pr1, pr0 - pr1, 1) * 0.25
                contrast = peak - np.maximum(bl, br)
                good = alone[sl] & okl & okr & (contrast >= max(5.0, self.low_threshold if hasattr(self, "low_threshold") else 5.0))
                widths[sl][good] = (xr - xl)[good]
        self.measurements = []
        bounds = np.cumsum([0] + [len(s_) for s_ in samples])
        exts = getattr(self, "_extended_ends", None) or []
        self._report("Measuring wires", 0.5, f"visible length of {len(self.wires)} wires")
        lengths = self._map_chunks(
            "visible", [(p, exts[i] if i < len(exts) else (False, False))
                        for i, p in enumerate(self.wires)], w)
        for i, p in enumerate(self.wires):
            p = np.asarray(p)
            wv = widths[bounds[i]:bounds[i + 1]]
            wv = wv[np.isfinite(wv)]
            trunc = False
            for e in (p[0], p[-1]):
                x, y = e
                if x < border or y < border or x > W - 1 - border or y > H - 1 - border:
                    trunc = True
                elif blocked[min(int(round(y)), H - 1), min(int(round(x)), W - 1)]:
                    trunc = True
            length = lengths[i]
            m = dict(length=length, width=float(np.median(wv)) if len(wv) >= 3 else float("nan"),
                     truncated=trunc)
            if pixel_size:
                m["length_um"] = length * pixel_size
                m["width_um"] = m["width"] * pixel_size
            self.measurements.append(m)
        self.pixel_size = pixel_size
        return self.measurements

    def set_pixel_size(self, pixel_size):
        """
        Set (or clear, with None) the scale after measuring: updates
        ``length_um`` / ``width_um`` of every wire and the graph attributes.
        """
        self.pixel_size = pixel_size or None
        for m in getattr(self, "measurements", None) or []:
            m.pop("length_um", None)
            m.pop("width_um", None)
            if self.pixel_size:
                m["length_um"] = m["length"] * self.pixel_size
                m["width_um"] = m["width"] * self.pixel_size
        L = getattr(self, "L", None)
        if L is not None:
            for n, d in L.nodes(data=True):
                if isinstance(n, str):
                    continue
                d.pop("length_um", None)
                d.pop("width_um", None)
                m = self.measurements[n]
                for k in ("length_um", "width_um"):
                    if k in m and not np.isnan(m[k]):
                        d[k] = float(m[k])

    def _visible_length(self, p, i, img=None):
        """
        Length of the wire as seen in the image: without the bridges added by
        ``extend_ends`` and with each end cut where the brightness along the
        wire falls below half of its contrast (the ridge filter keeps
        responding a few px past the real tip).
        """
        ext = self._extended_ends[i] if getattr(self, "_extended_ends", None) and \
            i < len(self._extended_ends) else (False, False)
        return _visible_length_of(self.img, self.wire_width, p, ext)

    def measurement_table(self, path, only_graph=True):
        """Write the measurements as CSV (one row per wire; node id = ``wire``)."""
        import csv
        ids = [n for n in self.L.nodes if not isinstance(n, str)] if only_graph \
            else range(len(self.wires))
        keys = ["length", "width", "truncated"]
        if getattr(self, "pixel_size", None):
            keys += ["length_um", "width_um"]
        with open(path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["wire", "degree"] + keys)
            for i in ids:
                m = self.measurements[i]
                deg = self.L.degree(i) if i in self.L else 0
                wr.writerow([i, deg] + [m[k] for k in keys])

    def measurement_summary(self, only_graph=True):
        """Medians and quartiles of length and width (complete wires for length)."""
        ids = [n for n in self.L.nodes if not isinstance(n, str)] if only_graph \
            else range(len(self.wires))
        M = [self.measurements[i] for i in ids]
        L_all = np.array([m["length"] for m in M])
        L_ok = np.array([m["length"] for m in M if not m["truncated"]])
        Wd = np.array([m["width"] for m in M])
        Wd = Wd[np.isfinite(Wd)]
        q = lambda a: tuple(np.percentile(a, [25, 50, 75])) if len(a) else (np.nan,) * 3  # noqa: E731
        return dict(n=len(M), n_truncated=int(len(L_all) - len(L_ok)),
                    length_q=q(L_ok), length_all_q=q(L_all), width_q=q(Wd), n_width=len(Wd))

    # ---------------------------------------------------------------- 5. graphs
    def _wires_changed(self):
        """Forget what was cached about the wires (after they are traced or edited)."""
        self.__dict__.pop("_arc_cache", None)
        self.__dict__.pop("_path_cache", None)
        self.__dict__.pop("_dense_cache", None)
        self.__dict__.pop("_seg_path_cache", None)

    def _dense(self, p):
        """``resample_polyline(p, 1.0)`` of a wire, cached (do not modify it)."""
        cache = self.__dict__.setdefault("_dense_cache", {})
        hit = cache.get(id(p))
        if hit is not None and hit[0] is p:
            return hit[1]
        s = resample_polyline(p, 1.0)
        cache[id(p)] = (p, s)
        return s

    def build_graphs(self, drop_dangling=False):
        """
        Build ``self.L`` (nodes = wires, edges = contacts) and the spatial graph
        ``self.G`` (nodes = contacts, edges = pieces of wire between them).

        With ``drop_dangling`` (the "clean network" option) only the paths
        between the Vin and Vout electrodes are kept (``keep_electrode_paths``):
        in ``L`` the wires on some Vin-Vout path, and in ``G`` and ``S`` the
        pieces of wire on such a path, so dead ends (also the end pieces of a
        kept wire beyond the contacts it is connected through) are dropped.
        Without electrodes nothing is removed.
        """
        self._drop_dangling = drop_dangling
        L = nx.Graph()
        removed = getattr(self, "removed_wires", set())
        for i, p in enumerate(self.wires):
            if i in removed:
                continue
            p = np.asarray(p)
            c = p.mean(axis=0)
            paths = self.__dict__.setdefault("_path_cache", {})
            if i not in paths:
                paths[i] = _path_string(resample_polyline(p, 3.0))
            meas = self.measurements[i] if getattr(self, "measurements", None) else {}
            extra = {k: (float(v) if not isinstance(v, bool) else v) for k, v in meas.items()
                     if k != "length" and not (isinstance(v, float) and np.isnan(v))}
            L.add_node(i, x=float(c[0]), y=float(c[1]),
                       length=float(meas.get("length", polyline_length(p))), **extra,
                       x0=float(p[0, 0]), y0=float(p[0, 1]),
                       x1=float(p[-1, 0]), y1=float(p[-1, 1]),
                       path=paths[i])
        for i, j, x, y in self.contacts:
            if i in removed or j in removed:
                continue
            L.add_edge(i, j, x=float(x), y=float(y))
        self.electrode_pos = {}
        counters = {"Vin": 0, "Vout": 0}
        for name, i, x, y in self.electrode_contacts:
            if i in removed:
                continue
            node = f"{name}_{counters[name]}"
            counters[name] += 1
            L.add_node(node, x=float(x), y=float(y))
            L.add_edge(node, i, x=float(x), y=float(y))
            self.electrode_pos[node] = (x, y)
        L.remove_edges_from([(u, v) for u, v in L.edges if isinstance(u, str) and isinstance(v, str)])
        self.L_full = L.copy()
        if drop_dangling:
            keep_electrode_paths(L)
        self.L = L
        self.G = self._spatial_graph(L)
        if drop_dangling:
            keep_electrode_paths(self.G)
            keep_electrode_paths(self.S)
        return L

    def remove_wires(self, ids, drop_dangling=None):
        """
        Delete wires by hand (false detections): they and their contacts leave
        the graph, which is rebuilt (dangling wires dropped again if the last
        build dropped them). Undo with ``restore_wires``.
        """
        self.removed_wires |= {int(i) for i in ids}
        self._rebuild(drop_dangling)

    def restore_wires(self, ids=None):
        """Undo ``remove_wires`` for ``ids`` (all of them if None)."""
        if ids is None:
            self.removed_wires = set()
            if "_traced" in self.__dict__:
                self._traced["removed"] = set()
        else:
            self.removed_wires -= {int(i) for i in ids}
        self._rebuild(None)

    def _rebuild(self, drop_dangling):
        if drop_dangling is None:
            drop_dangling = getattr(self, "_drop_dangling", False)
        self.build_graphs(drop_dangling=drop_dangling)

    def wire_at(self, x, y, radius=None):
        """Index of the wire whose center line passes closest to (x, y), or None."""
        radius = radius if radius is not None else max(3.0, 1.5 * self.wire_width)
        best, bd = None, radius
        for i, p in enumerate(self.wires):
            if i in self.removed_wires:
                continue
            p = np.asarray(p)
            if (p[:, 0].min() - radius > x or p[:, 0].max() + radius < x or
                    p[:, 1].min() - radius > y or p[:, 1].max() + radius < y):
                continue
            d = np.hypot(*(resample_polyline(p, 1.0) - (x, y)).T).min()
            if d < bd:
                best, bd = i, d
        return best

    def _spatial_graph(self, L):
        """Nodes = contacts (and electrode nodes); edges = wire pieces between them."""
        G = nx.Graph()
        coords = []
        self.electrode_pos = getattr(self, "electrode_pos", {})
        on_wire = {i: [] for i in L.nodes if not isinstance(i, str)}
        for u, v, d in L.edges(data=True):
            if isinstance(u, str) or isinstance(v, str):
                node, wire = (u, v) if isinstance(u, str) else (v, u)
                G.add_node(node)
                on_wire[wire].append((d["x"], d["y"], node))
                continue
            nid = len(coords)
            coords.append((d["y"], d["x"]))
            G.add_node(nid)
            on_wire[u].append((d["x"], d["y"], nid))
            on_wire[v].append((d["x"], d["y"], nid))
        # position of each contact along its wire; cached, as it does not change
        # when wires are deleted by hand and the graph is rebuilt
        cache = self.__dict__.setdefault("_arc_cache", {})
        wire_order = {}
        for wire, items in on_wire.items():
            if not items:
                wire_order[wire] = []
                continue
            missing = [t for t in items if (wire, t[0], t[1]) not in cache]
            if missing:
                p = self._dense(self.wires[wire])
                _, idx = cKDTree(p).query([(t[0], t[1]) for t in missing])
                for t, k in zip(missing, np.atleast_1d(idx)):
                    cache[(wire, t[0], t[1])] = int(k)
            order = sorted(items, key=lambda t: cache[(wire, t[0], t[1])])
            wire_order[wire] = [(cache[(wire, x, y)], node, x, y) for x, y, node in order]
            for (_, _, a), (_, _, b) in zip(order[:-1], order[1:]):
                if a != b:
                    G.add_edge(a, b, wire=int(wire))
        self.node_coords = np.array(coords, float).reshape(-1, 2)
        self._wire_order = wire_order
        self.S = self._segment_graph(tips=True)
        return G

    def _segment_graph(self, tips=False):
        """
        ``self.S``: nodes = wire segments (the piece of a wire between two
        consecutive contacts), edges = how two segments touch at a contact:

        * ``kind="wire"``: two consecutive segments of the same wire (the wire
          continues through the contact; only the wire's own resistance).
        * ``kind="junction"``: segments of two different wires in contact
          (a wire-wire junction).
        * ``kind="electrode"``: a segment touching an electrode node.

        Every edge has ``contact``, the id of the contact (junction) it comes
        from, so the edges born from the same junction share it, plus
        ``wires`` (the two wire ids) and ``junction_type``: "cross" (two wires
        crossing: 4 junction + 2 wire edges), "T" (a wire ending on another:
        2 + 1) or "ends" (two wire ends touching: 1 + 0).

        Unlike the line graph of the skeleton method, where every segment
        meeting at a junction is joined to every other one and nothing tells
        a wire going on from a contact with another wire, here each segment
        knows its wire, so both kinds of edges are told apart.

        With ``tips`` (always used by ``build_graphs``; the cleaning then drops
        them, as they are dead ends) the end pieces of every wire in ``L``, beyond its first and last contact, are segments too
        (``contact0``/``contact1`` = "tip"), and a wire without contacts is a
        single isolated segment. Tips shorter than ``end_tolerance`` are left
        out: they are only the stub of a wire that ends on another one.
        """
        S = nx.Graph()
        at = {}                                  # contact node -> [(segment, wire)]
        min_tip = getattr(self, "end_tolerance", 1.5 * self.wire_width)
        seg_paths = self.__dict__.setdefault("_seg_path_cache", {})
        # 1. the segments of every wire: (k0, a, xa, ya) -> (k1, b, xb, yb)
        plan = []
        missing = []                             # (wire, [specs]) not in the cache
        for wire, order in self._wire_order.items():
            p = self._dense(self.wires[wire])
            if tips:
                start, end = (0, None) + tuple(p[0]), (len(p) - 1, None) + tuple(p[-1])
                if not order:
                    order = [start, end]
                else:
                    if order[0][0] >= min_tip:
                        order = [start] + order
                    if len(p) - 1 - order[-1][0] >= min_tip:
                        order = order + [end]
            segs = [(k0, a, xa, ya, k1, b, xb, yb)
                    for (k0, a, xa, ya), (k1, b, xb, yb) in zip(order[:-1], order[1:])
                    if not (a == b and a is not None)]
            plan.append((wire, p, segs))
            # the piece depends only on these: cached across rebuilds
            new = [(k0, k1, xa, ya, xb, yb) for k0, a, xa, ya, k1, b, xb, yb in segs
                   if (wire, k0, k1, xa, ya, xb, yb) not in seg_paths]
            if new:
                missing.append((wire, new))
        # 2. length and path of the new segments (worker processes if many)
        if missing:
            self._report("Building the graph", 0.5,
                         f"{sum(len(s) for _, s in missing)} wire segments")
            done = self._map_chunks("segments", [(self.wires[w_], s) for w_, s in missing], None)
            for (w_, specs), res in zip(missing, done):
                for spec, val in zip(specs, res):
                    seg_paths[(w_,) + spec] = val
        # 3. the graph
        for wire, p, segs in plan:
            for k0, a, xa, ya, k1, b, xb, yb in segs:
                piece = p[k0:k1 + 1] if k1 > k0 else np.array([(xa, ya), (xb, yb)])
                c = piece[len(piece) // 2]
                sid = S.number_of_nodes()
                length, path = seg_paths[(wire, k0, k1, xa, ya, xb, yb)]
                S.add_node(sid, wire=int(wire), x=float(c[0]), y=float(c[1]),
                           length=length,
                           contact0="tip" if a is None else str(a),
                           contact1="tip" if b is None else str(b),
                           path=path)
                for node in (a, b):
                    if node is not None:
                        at.setdefault(node, []).append((sid, wire))
        for node, segs in at.items():
            if isinstance(node, str):            # electrode
                x, y = self.electrode_pos[node]
                S.add_node(node, x=float(x), y=float(y))
                for sid, _ in segs:
                    S.add_edge(node, sid, kind="electrode", contact=node, x=float(x), y=float(y))
                continue
            y, x = self.node_coords[node]
            # how many segments of each of the two wires meet here: 2 + 2 is a
            # crossing (4 junction edges), 2 + 1 a wire ending on another (2),
            # 1 + 1 two wire ends touching (1)
            per = collections.Counter(w for _, w in segs)
            ws = sorted(per)
            jtype = {4: "cross", 3: "T", 2: "ends"}.get(sum(per.values()), "other")
            for m, (s1, w1) in enumerate(segs):
                for s2, w2 in segs[m + 1:]:
                    S.add_edge(s1, s2, kind="wire" if w1 == w2 else "junction",
                               contact=int(node), junction_type=jtype,
                               wires=",".join(map(str, ws)), x=float(x), y=float(y))
        return S


    # ------------------------------------------- electrodes after the tracing
    def _traced_state(self):
        """
        The wires as they were traced, kept the first time the electrodes are
        changed after tracing, so that they can be changed again (or removed)
        without losing what lies under the previous ones.
        """
        b = self.__dict__.get("_traced")
        if b is None:
            ext = getattr(self, "_extended_ends", None)
            if not ext or len(ext) != len(self.wires):
                ext = [(False, False)] * len(self.wires)
            b = dict(wires=[np.asarray(p, float) for p in self.wires], ext=list(ext),
                     masks=((self.electrode_mask1, self.electrode_mask2)
                            if self.has_electrodes else None))
            self._traced = b
            self._origin = list(range(len(self.wires)))
        return b

    def _removed_traced(self):
        """Wires deleted by hand, as indices of the wires as traced."""
        b = self.__dict__.get("_traced")
        if b is None:
            return set(self.removed_wires)
        origin = self._origin
        present = set(origin)
        return ({origin[i] for i in self.removed_wires if i < len(origin)}
                | {o for o in b.get("removed", ()) if o not in present})

    @property
    def traced_with_electrodes(self):
        """True if the electrodes were already used while tracing."""
        b = self.__dict__.get("_traced")
        return (b["masks"] is not None) if b is not None else bool(self.has_electrodes)

    def apply_electrodes(self, path1=None, path2=None, clean_network=None,
                         contact_distance=None, end_tolerance=None):
        """
        Add (or change, or remove with no arguments) the Vin / Vout electrodes
        of an already traced image **without tracing it again**.

        The wires traced without electrodes are cut where they enter an
        electrode mask: the parts inside are dropped (they are the electrode,
        or wires hidden under it), a wire that crosses an electrode becomes two
        wires, and pieces shorter than ``min_length`` are dropped, which is
        what tracing with the masks does (the ridge response is zeroed inside
        them). Then the contacts, measurements and graphs are rebuilt, with
        ``Vin_i`` / ``Vout_i`` nodes for the wires that reach each electrode.
        Wires deleted by hand stay deleted.

        Only the steps after tracing are repeated (seconds instead of
        minutes). The result differs from tracing with the masks from the
        start only in details at the edge of the electrodes (a wire end that
        was trimmed or extended there).

        If the image was traced with electrodes, the wires inside those masks
        were never traced: new masks can only take more away, and removing
        them goes back to the graph as traced.
        """
        base = self._traced_state()
        removed_base = self._removed_traced()
        base["removed"] = removed_base
        if path1 is None and path2 is None:
            if base["masks"] is not None:
                self.electrode_mask1, self.electrode_mask2 = base["masks"]
                self.has_electrodes = True
            else:
                self.has_electrodes = False
                self.__dict__.pop("electrode_mask1", None)
                self.__dict__.pop("electrode_mask2", None)
        else:
            if path1 is None or path2 is None:
                raise ValueError("Pass both electrode masks (Vin and Vout), or none to remove them.")
            self.load_electrodes(path1, path2)
            if self.electrode_mask1.shape != self.img.shape[:2]:
                raise ValueError(f"The electrode masks are {self.electrode_mask1.shape}, "
                                 f"the image {self.img.shape[:2]}.")
        H, W = self.img.shape[:2]
        inside = (self.electrode_mask1 | self.electrode_mask2) if self.has_electrodes else None
        min_len = getattr(self, "min_length", 0) or 0
        wires, ext, new_origin = [], [], []
        self._report("Finding contacts", 0, "cutting the wires at the electrodes", force=True)
        for b_i, (p, e) in enumerate(zip(base["wires"], base["ext"])):
            if inside is not None:
                lo = np.floor(p.min(0)).astype(int)
                hi = np.ceil(p.max(0)).astype(int)
                touches = inside[max(lo[1], 0):min(hi[1], H - 1) + 1,
                                 max(lo[0], 0):min(hi[0], W - 1) + 1].any()
            else:
                touches = False
            if not touches:
                wires.append(p)
                ext.append(tuple(e))
                new_origin.append(b_i)
                continue
            s = resample_polyline(p, 0.5)
            xi = np.clip(np.round(s[:, 0]).astype(int), 0, W - 1)
            yi = np.clip(np.round(s[:, 1]).astype(int), 0, H - 1)
            out = ~inside[yi, xi]
            d = np.diff(np.r_[0, out.astype(np.int8), 0])
            for a, z in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                q = s[a:z]
                if len(q) < 2 or polyline_length(q) < min_len:
                    continue
                wires.append(q)
                ext.append((bool(e[0]) and a == 0, bool(e[1]) and z == len(s)))
                new_origin.append(b_i)
        self.wires, self._extended_ends, self._origin = wires, ext, new_origin
        self.removed_wires = {k for k, o in enumerate(new_origin) if o in removed_base}
        # areas where nothing was traced (used to protect wire ends)
        inside_all = inside
        for m in (self.exclude_mask, getattr(self, "margin_mask", None)):
            if m is not None:
                inside_all = m if inside_all is None else (inside_all | m)
        self._inside = inside_all
        self._wires_changed()
        self._report("Finding contacts", 0, f"{len(self.wires)} wires", force=True)
        self._find_contacts(contact_distance if contact_distance is not None
                            else getattr(self, "contact_distance", None),
                            end_tolerance if end_tolerance is not None
                            else getattr(self, "end_tolerance", None))
        self._report("Measuring wires", 0, f"{len(self.wires)} wires", force=True)
        self.measure_wires(pixel_size=getattr(self, "pixel_size", None))
        self._report("Building the graph", 0, f"{len(self.contacts)} contacts", force=True)
        if clean_network is None:
            clean_network = getattr(self, "_drop_dangling", False)
        self.build_graphs(drop_dangling=clean_network)
        self._report("Building the graph", 1.0, "done", force=True)
        return self.L

    def save_wires(self, path):
        """
        Save the traced wires (``.npz``) to rebuild the graph later with
        ``WireAnalysis.load_wires``, e.g. to add the electrodes, without
        tracing the image again. Keeps the wires as traced (before any
        ``apply_electrodes``), the tracing parameters, the areas to ignore and
        the wires deleted by hand.
        """
        b = self.__dict__.get("_traced")
        if b is None:
            wires = [np.asarray(p, float) for p in self.wires]
            ext = getattr(self, "_extended_ends", None) or [(False, False)] * len(wires)
            masks = (self.electrode_mask1, self.electrode_mask2) if self.has_electrodes else None
        else:
            wires, ext, masks = b["wires"], b["ext"], b["masks"]
        removed = sorted(self._removed_traced())
        n = np.array([len(p) for p in wires], np.int64)
        pts = np.vstack(wires).astype(np.float32) if wires else np.zeros((0, 2), np.float32)
        H, W = self.img.shape[:2]
        data = dict(
            version=1, shape=np.array([H, W]), points=pts, counts=n,
            extended=np.array(ext, bool).reshape(-1, 2), removed=np.array(removed, np.int64),
            wire_width=self.wire_width, invert=bool(getattr(self, "invert", False)),
            seed_threshold=getattr(self, "seed_threshold", np.nan),
            low_threshold=getattr(self, "low_threshold", np.nan),
            min_length=getattr(self, "min_length", 0.0) or 0.0,
            contact_distance=getattr(self, "contact_distance", np.nan),
            end_tolerance=getattr(self, "end_tolerance", np.nan),
            drop_dangling=bool(getattr(self, "_drop_dangling", False)),
            pixel_size=getattr(self, "pixel_size", None) or np.nan,
            image=str(self.original_img_path or ""))
        if self.exclude_mask is not None:
            data["exclude"] = np.packbits(self.exclude_mask)
        if masks is not None:
            data["electrode1"] = np.packbits(masks[0])
            data["electrode2"] = np.packbits(masks[1])
        np.savez_compressed(path, **data)

    @classmethod
    def load_wires(cls, path, img_path=None, img=None, electrodes=None,
                   clean_network=None, pixel_size=None, progress=None):
        """
        Rebuild a ``WireAnalysis`` from the wires saved by ``save_wires`` and
        the same micrograph, without tracing it again: only contacts,
        measurements and graphs are computed. ``electrodes`` = (Vin, Vout)
        masks to apply (see ``apply_electrodes``); without them the electrodes
        saved with the wires, if any, are used.
        """
        d = np.load(path, allow_pickle=False)
        if img_path is None and img is None:
            img_path = str(d["image"]) or None
            if not img_path:
                raise ValueError("Pass the micrograph the wires were traced on.")
        self = cls(img_path=img_path, img=img, wire_width=float(d["wire_width"]),
                   invert=bool(d["invert"]))
        H, W = (int(v) for v in d["shape"])
        if self.img.shape[:2] != (H, W):
            raise ValueError(f"The wires were traced on an image of {H} x {W} px; "
                             f"this one is {self.img.shape[0]} x {self.img.shape[1]} px.")
        self.progress = progress
        unpack = lambda a: np.unpackbits(a, count=H * W).reshape(H, W).astype(bool)  # noqa: E731
        for k in ("seed_threshold", "low_threshold", "contact_distance", "end_tolerance"):
            v = float(d[k])
            if np.isfinite(v):
                setattr(self, k, v)
        self.min_length = float(d["min_length"])
        if "exclude" in d:
            self.exclude_mask = unpack(d["exclude"])
        w = self.wire_width
        self.margin_mask = empty_margin_mask(self.img, int(round(2 * max(0.8, 0.35 * w) + w)))
        pts, counts = d["points"].astype(float), d["counts"]
        cuts = np.cumsum(counts)[:-1]
        self.wires = [p for p in np.split(pts, cuts)] if len(counts) else []
        self._extended_ends = [tuple(map(bool, e)) for e in d["extended"]]
        self.removed_wires = {int(i) for i in d["removed"]}
        if "electrode1" in d:
            self.electrode_mask1 = unpack(d["electrode1"])
            self.electrode_mask2 = unpack(d["electrode2"])
            self.has_electrodes = True
        self._traced_state()["removed"] = set(self.removed_wires)
        ps = pixel_size if pixel_size is not None else float(d["pixel_size"])
        self.pixel_size = ps if ps and np.isfinite(ps) else None
        self._drop_dangling = bool(d["drop_dangling"]) if clean_network is None else clean_network
        if electrodes is not None:
            self.apply_electrodes(*electrodes)
        else:
            self.apply_electrodes()
        return self

    # ---------------------------------------------------------------- export
    def save_graph(self, path, save_line_graph=True, segments=False):
        """
        Export to .graphml: the wire graph ``L`` (default; nodes = wires), the
        spatial graph ``G`` (nodes = contacts, with ``x``/``y``) or, with
        ``segments``, the segment graph ``S`` (nodes = wire segments, each
        edge with ``kind`` = "wire", "junction" or "electrode").
        """
        if segments:
            H = self.S.copy()
            ps = getattr(self, "pixel_size", None)
            if ps:
                for n, d in H.nodes(data=True):
                    if "length" in d:
                        d["length_um"] = d["length"] * ps
        elif save_line_graph:
            H = self.L.copy()
        else:
            H = self.G.copy()
            for n in H.nodes:
                if n in self.electrode_pos:
                    x, y = self.electrode_pos[n]
                else:
                    y, x = self.node_coords[n]
                H.nodes[n]["x"], H.nodes[n]["y"] = float(x), float(y)
        H.graph["image_height"], H.graph["image_width"] = map(int, self.img.shape[:2])
        H.graph["method"] = "wire_tracing"
        nx.write_graphml(H, path)

    def wire_label_image(self, thickness=None, wires=None):
        """Image with each wire drawn with its index + 1 (0 = background)."""
        thickness = thickness or max(1, int(round(self.wire_width)))
        lab = np.zeros(self.img.shape[:2], np.int32)
        ids = range(len(self.wires)) if wires is None else wires
        for i in ids:
            p = np.round(self.wires[i]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(lab, [p], False, int(i) + 1, thickness=thickness)
        return lab

    def free_memory(self):
        """Drop the cached orientation scores and the occupancy map."""
        self.close_pool()
        if hasattr(self, "_cache"):
            self._cache.clear()
        for a in ("occupancy", "_cont", "_bg", "_lowbg", "_nb_setup"):
            if hasattr(self, a):
                delattr(self, a)

    # ---------------------------------------------------------------- pipeline
    def complete_analysis(self, electrodes_path=None, clean_network=False, save_graph_path=None,
                          n_orientations=16, seed_threshold=None, low_threshold=None,
                          max_gap=1, join_distance=None, min_length=None,
                          contact_distance=None, end_tolerance=None, extend_ends=True,
                          split_gaps=True,
                          continuity_length=None, exclude_mask=None, pixel_size=None,
                          short_wires=False,
                          keep_scores=False, verbose=False, progress=None):
        """
        Run the whole pipeline. Returns ``self.L``. See ``_run_analysis``;
        the worker processes (``n_jobs``) are kept for all its steps and
        stopped at the end.
        """
        self._pool_session = True
        try:
            return self._run_analysis(electrodes_path=electrodes_path, clean_network=clean_network,
                                      save_graph_path=save_graph_path,
                                      n_orientations=n_orientations, seed_threshold=seed_threshold,
                                      low_threshold=low_threshold, max_gap=max_gap,
                                      join_distance=join_distance, min_length=min_length,
                                      contact_distance=contact_distance,
                                      end_tolerance=end_tolerance, extend_ends=extend_ends,
                                      split_gaps=split_gaps, continuity_length=continuity_length,
                                      exclude_mask=exclude_mask, pixel_size=pixel_size,
                                      short_wires=short_wires, keep_scores=keep_scores,
                                      verbose=verbose, progress=progress)
        finally:
            self._pool_session = False
            self.close_pool()

    def _run_analysis(self, electrodes_path=None, clean_network=False, save_graph_path=None,
                      n_orientations=16, seed_threshold=None, low_threshold=None,
                      max_gap=1, join_distance=None, min_length=None,
                      contact_distance=None, end_tolerance=None, extend_ends=True,
                      split_gaps=True,
                      continuity_length=None, exclude_mask=None, pixel_size=None,
                      short_wires=False,
                      keep_scores=False, verbose=False, progress=None):
        """
        Run the whole pipeline. Returns ``self.L``. ``progress``, if given, is
        called as ``progress(stage, fraction, detail)`` while it runs
        (fraction of the whole analysis, 0 to 1), a few times per second.

        ``short_wires=True`` is for samples of short rods (a few widths long)
        or of beaded wires (rows of bright beads with dimmer gaps): it shortens
        the continuity check to ``SHORT_CONTINUITY`` x width and the shortest
        wire kept to ``SHORT_MIN_LENGTH`` x width, unless ``continuity_length``
        or ``min_length`` are given. With the defaults (5 and 4 widths) a rod
        shorter than ~5 widths is erased by the line opening, and on a beaded
        wire the opening keeps only the level of the gaps, so neither is traced.
        """
        import time
        t0 = time.time()

        def log(msg):
            if verbose:
                print(f"[{time.time() - t0:6.1f} s] {msg}")

        if progress is not None:
            self.progress = progress
        if short_wires:
            w = self.wire_width
            if continuity_length is None:
                continuity_length = self.SHORT_CONTINUITY * w
            if min_length is None:
                min_length = self.SHORT_MIN_LENGTH * w
            log(f"Short or beaded wires: continuity over {continuity_length:.1f} px, "
                f"wires from {min_length:.1f} px.")

        if electrodes_path:
            self.load_electrodes(*electrodes_path)
            log("Electrode masks loaded.")
        if exclude_mask is not None:
            self.load_exclusion(exclude_mask)
            log("Exclusion mask loaded.")
        self.orientation_scores(n_orientations=n_orientations,
                                continuity_length=continuity_length)
        log(f"Orientation scores ({n_orientations} orientations), noise = {self.noise:.1f}.")
        self.trace(seed_threshold=seed_threshold, low_threshold=low_threshold,
                   max_gap=max_gap, min_length=min_length)
        log(f"Traced {len(self.raw_wires)} pieces "
            f"(seed >= {self.seed_threshold:.1f}, continue >= {self.low_threshold:.1f}).")
        self._report("Joining pieces of wires", 0, f"{len(self.raw_wires)} pieces", force=True)
        self.join(max_distance=join_distance)
        log(f"Joined into {len(self.wires)} wires.")
        if split_gaps:
            self._report("Closing gaps at wire ends", 0, f"{len(self.wires)} wires", force=True)
            n = self.split_at_gaps()
            log(f"Cut {n} wires where the trace crossed a dark gap ({len(self.wires)} wires).")
        if extend_ends:
            self._report("Closing gaps at wire ends", 0, f"{len(self.wires)} wires", force=True)
            n = self.extend_ends()
            log(f"Trimmed {self.n_trimmed} wire ends that overshot their tip; "
                f"extended {n} up to the wire they run into.")
        self._report("Finding contacts", 0, f"{len(self.wires)} wires", force=True)
        self.find_contacts(contact_distance=contact_distance, end_tolerance=end_tolerance)
        log(f"{len(self.contacts)} wire-wire contacts, "
            f"{len(self.electrode_contacts)} electrode contacts.")
        self._report("Measuring wires", 0, f"{len(self.wires)} wires", force=True)
        self.measure_wires(pixel_size=pixel_size)
        self._report("Building the graph", 0, f"{len(self.contacts)} contacts", force=True)
        self.build_graphs(drop_dangling=clean_network)
        log(f"Wire graph: {self.L.number_of_nodes()} nodes, {self.L.number_of_edges()} edges.")
        if not keep_scores:
            self.free_memory()
        if save_graph_path:
            self.save_graph(save_graph_path)
            log(f"Saved to {save_graph_path}.")
        self._report("Building the graph", 1.0, "done", force=True)
        return self.L
