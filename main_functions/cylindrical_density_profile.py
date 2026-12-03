from __future__ import annotations

"""Cylindrical (axis-centred) number-density profiles from saved coordinate arrays.

Generalises the 3D RDF to a cylindrical geometry: particles are binned by their
perpendicular distance ``rho`` from a (moving) axis and by their height ``h``
along that axis, both measured from a per-frame reference centre (e.g. the
centre of mass of a protein).  The 1-D profile rho(r) is the density inside an
exact height window [h_min, h_max]; the optional 2-D map rho(r, h) lets the
window be chosen/validated after the fact.

Geometry is evaluated here in NumPy on a *broad, static* selection (e.g. all
water oxygens), so no per-frame dynamic VMD selection is required.

Units: lengths in the units of the coordinates (A); densities in 1/A^3.
"""

from typing import Any, Iterable

import numpy as np


def _axis_index(axis: str | int) -> int:
    if isinstance(axis, str):
        key = axis.strip().lower()
        if key not in {"x", "y", "z"}:
            raise ValueError("axis must be 'x', 'y', or 'z'.")
        return "xyz".index(key)
    if int(axis) not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2.")
    return int(axis)


def reference_centers(
    ref_coords: np.ndarray,
    weights: np.ndarray | None = None,
    ref_counts: np.ndarray | None = None,
) -> np.ndarray:
    """Per-frame (optionally weighted) centre of a reference group.

    ``ref_coords`` is (frames, M, 3) and must already be whole (unwrapped
    across periodic boundaries) so that the centre is meaningful.  ``weights``
    (length M, e.g. atomic masses) gives a centre of mass; ``None`` gives the
    geometric centre.  ``ref_counts`` handles zero-padded ragged frames.
    """
    ref = np.asarray(ref_coords, dtype=np.float64)
    if ref.ndim != 3 or ref.shape[2] != 3:
        raise ValueError("ref_coords must have shape (frames, atoms, 3).")
    n_frames, n_atoms, _ = ref.shape
    w = np.ones(n_atoms) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape[0] != n_atoms:
        raise ValueError(f"weights has length {w.shape[0]} but reference has {n_atoms} atoms.")
    if ref_counts is not None:
        counts = np.asarray(ref_counts, dtype=np.int64).reshape(-1)
        mask = np.arange(n_atoms)[None, :] < counts[:, None]
        wf = w[None, :] * mask
    else:
        wf = np.broadcast_to(w[None, :], (n_frames, n_atoms))
    total = wf.sum(axis=1)
    if np.any(total <= 0):
        raise ValueError("Reference group has zero total weight in at least one frame.")
    return np.einsum("fa,fad->fd", wf, ref) / total[:, None]


def make_radial_edges(
    r_max: float,
    dr: float,
    *,
    r_min: float = 0.0,
    bin_mode: str = "linear",
) -> np.ndarray:
    """Radial bin edges. ``equal_area`` gives bins of equal annulus area
    (constant expected count for uniform density) with area ~ pi*dr*(2*r_max-dr)/n."""
    r_min, r_max, dr = float(r_min), float(r_max), float(dr)
    if r_min < 0 or r_max <= r_min or dr <= 0:
        raise ValueError("Require 0 <= r_min < r_max and dr > 0.")
    mode = bin_mode.strip().lower()
    if mode == "linear":
        n = max(1, int(np.ceil((r_max - r_min) / dr - 1e-9)))
        return r_min + dr * np.arange(n + 1, dtype=np.float64)
    if mode == "equal_area":
        n = max(1, int(round((r_max - r_min) / dr)))
        return np.sqrt(np.linspace(r_min**2, r_max**2, n + 1))
    raise ValueError("bin_mode must be 'linear' or 'equal_area'.")


def accumulate_cylindrical_histogram(
    coords: np.ndarray,
    centers: np.ndarray,
    box: np.ndarray,
    *,
    axis: str | int = "z",
    r_edges: np.ndarray,
    h_window: tuple[float, float],
    h_map_edges: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    frame_chunk: int = 64,
) -> dict[str, np.ndarray]:
    """Accumulate per-frame histograms for one coordinate block.

    Returns ``hist_r_frames`` (frames, nr): counts per radial bin inside the
    exact height window, and (if ``h_map_edges``) ``hist_rh`` summed over frames.
    Per-frame histograms are kept so block/jackknife errors can be formed.
    """
    xyz = np.asarray(coords)
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError("coords must have shape (frames, atoms, 3).")
    n_frames, n_atoms, _ = xyz.shape
    centers = np.asarray(centers, dtype=np.float64)
    if centers.shape != (n_frames, 3):
        raise ValueError(f"centers must have shape ({n_frames}, 3), got {centers.shape}.")
    box = np.asarray(box, dtype=np.float64)
    if box.shape == (3,):
        box = np.broadcast_to(box, (n_frames, 3))
    if box.shape != (n_frames, 3) or np.any(box <= 0):
        raise ValueError("box must be positive with shape (3,) or (frames, 3).")
    ax = _axis_index(axis)
    p1, p2 = [i for i in range(3) if i != ax]
    h_lo, h_hi = float(h_window[0]), float(h_window[1])
    if h_hi <= h_lo:
        raise ValueError("h_window must satisfy h_min < h_max.")
    r_edges = np.asarray(r_edges, dtype=np.float64)
    r_max2 = r_edges[-1] ** 2
    nr = r_edges.size - 1
    cnt = None if counts is None else np.asarray(counts, dtype=np.int64).reshape(-1)

    hist_r = np.zeros((n_frames, nr), dtype=np.float64)
    hist_rh = None
    if h_map_edges is not None:
        h_map_edges = np.asarray(h_map_edges, dtype=np.float64)
        hist_rh = np.zeros((nr, h_map_edges.size - 1), dtype=np.float64)

    for s in range(0, n_frames, max(1, int(frame_chunk))):
        e = min(n_frames, s + frame_chunk)
        block = np.asarray(xyz[s:e], dtype=np.float64)
        d = block - centers[s:e, None, :]
        b = box[s:e, None, :]
        d -= b * np.rint(d / b)  # minimum image about the axis point
        rho2 = d[..., p1] ** 2 + d[..., p2] ** 2
        h = d[..., ax]
        valid = np.ones(rho2.shape, dtype=bool)
        if cnt is not None:
            valid &= np.arange(n_atoms)[None, :] < cnt[s:e, None]
        in_r = valid & (rho2 < r_max2)
        in_win = in_r & (h >= h_lo) & (h < h_hi)
        for k in range(e - s):
            rk = np.sqrt(rho2[k][in_win[k]])
            hist_r[s + k] = np.histogram(rk, bins=r_edges)[0]
        if hist_rh is not None:
            hist_rh += np.histogram2d(
                np.sqrt(rho2[in_r]), h[in_r], bins=[r_edges, h_map_edges]
            )[0]
    out = {"hist_r_frames": hist_r}
    if hist_rh is not None:
        out["hist_rh"] = hist_rh
    return out


def cylindrical_density_profile(
    coord_blocks: Iterable[dict[str, Any]],
    *,
    axis: str | int = "z",
    r_max: float,
    dr: float,
    r_min: float = 0.0,
    bin_mode: str = "linear",
    h_window: tuple[float, float],
    h_map_range: tuple[float, float] | None = None,
    dh: float = 1.0,
    bulk_density: float | None = None,
    n_error_blocks: int = 5,
    frame_chunk: int = 64,
) -> dict[str, np.ndarray]:
    """Density profile rho(r) of a selection around a moving axis.

    ``coord_blocks`` yields dicts (one per trajectory file / frame chunk) with:
      ``coords`` (frames, N, 3), ``ref_coords`` (frames, M, 3) or ``centers``
      (frames, 3), ``box`` (3,) or (frames, 3); optional ``counts``,
      ``ref_weights``, ``ref_counts``.  Streaming blocks keeps memory bounded.

    The height window ``h_window`` is relative to the reference centre along
    ``axis`` (e.g. (-55, -20) reproduces ``zpcom-55 < z < zpcom-20``).

    rho(r_i) = sum_frames N_i / (n_frames * pi*(r_{i+1}^2 - r_i^2) * (h_max - h_min)).
    The window is rigid in the reference frame so the annulus volume is
    identical every frame.  Errors are the standard error over
    ``n_error_blocks`` contiguous frame blocks (captures time correlation
    better than treating frames as independent).
    """
    r_edges = make_radial_edges(r_max, dr, r_min=r_min, bin_mode=bin_mode)
    h_map_edges = None
    if h_map_range is not None:
        lo, hi = float(h_map_range[0]), float(h_map_range[1])
        h_map_edges = lo + float(dh) * np.arange(int(np.ceil((hi - lo) / dh - 1e-9)) + 1)

    per_frame, hist_rh = [], None
    for block in coord_blocks:
        centers = block.get("centers")
        if centers is None:
            if block.get("ref_coords") is None:
                raise ValueError("Each block needs either 'centers' or 'ref_coords'.")
            centers = reference_centers(
                block["ref_coords"], block.get("ref_weights"), block.get("ref_counts")
            )
        res = accumulate_cylindrical_histogram(
            block["coords"], centers, block["box"], axis=axis, r_edges=r_edges,
            h_window=h_window, h_map_edges=h_map_edges, counts=block.get("counts"),
            frame_chunk=frame_chunk,
        )
        per_frame.append(res["hist_r_frames"])
        if "hist_rh" in res:
            hist_rh = res["hist_rh"] if hist_rh is None else hist_rh + res["hist_rh"]
    if not per_frame:
        raise ValueError("No coordinate blocks were provided.")

    frames = np.concatenate(per_frame, axis=0)
    n_frames = frames.shape[0]
    height = float(h_window[1]) - float(h_window[0])
    area = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    volume = area * height
    rho = frames.sum(axis=0) / (n_frames * volume)

    nb = max(1, min(int(n_error_blocks), n_frames))
    rho_blocks = np.array([c.sum(axis=0) / (len(c) * volume) for c in np.array_split(frames, nb)])
    rho_err = rho_blocks.std(axis=0, ddof=1) / np.sqrt(nb) if nb > 1 else np.full_like(rho, np.nan)

    out: dict[str, np.ndarray] = {
        "r_edges": r_edges,
        "r": 0.5 * (r_edges[:-1] + r_edges[1:]),
        "rho": rho,
        "rho_err": rho_err,
        "mean_count": frames.mean(axis=0),
        "volume": volume,
        "n_frames": np.asarray(n_frames),
    }
    if bulk_density:
        out["g"] = rho / float(bulk_density)
        out["g_err"] = rho_err / float(bulk_density)
    if hist_rh is not None:
        out["h_edges"] = h_map_edges
        out["h"] = 0.5 * (h_map_edges[:-1] + h_map_edges[1:])
        vol_rh = area[:, None] * np.diff(h_map_edges)[None, :]
        out["rho_rh"] = hist_rh / (n_frames * vol_rh)
    return out
