# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

from math import factorial

import numpy as np
from scipy.linalg import orth, pinv, svd
from scipy.optimize import fmin_cobyla
from scipy.spatial import KDTree
from scipy.special import lpmv

from mne._fiff.constants import FIFF
from mne._fiff.pick import _picks_to_idx, pick_info
from mne.forward.forward import Forward
from mne.io import BaseRaw
from mne.surface import _CheckInside
from mne.transforms import Transform, apply_trans, invert_transform
from mne.utils import _check_option, _validate_type, logger, verbose

from ._description import _check_no_opmsss_method, _mark_opmsss_method
from .amm import (
    _AMM_SUPPORTED_COILS,
    _AMM_SUPPORTED_FRAMES,
    _check_origin,
    _get_origin_trans,
    _normalize_origin_frame,
    _rank_and_cond,
    _resolve_opm_picks,
)
from .projector import OPMSSSProjector

_MU0 = 1.25664e-6
_MSSS_MIN_REL_NORM = 1e-12
_MAG_D = np.array(
    [
        [0.0, 0.0],
        [np.sqrt(3.0 / 5.0) * 21e-3 / 2.0, np.sqrt(3.0 / 5.0) * 21e-3 / 2.0],
        [-np.sqrt(3.0 / 5.0) * 21e-3 / 2.0, np.sqrt(3.0 / 5.0) * 21e-3 / 2.0],
        [-np.sqrt(3.0 / 5.0) * 21e-3 / 2.0, -np.sqrt(3.0 / 5.0) * 21e-3 / 2.0],
        [np.sqrt(3.0 / 5.0) * 21e-3 / 2.0, -np.sqrt(3.0 / 5.0) * 21e-3 / 2.0],
        [0.0, np.sqrt(3.0 / 5.0) * 21e-3 / 2.0],
        [0.0, -np.sqrt(3.0 / 5.0) * 21e-3 / 2.0],
        [np.sqrt(3.0 / 5.0) * 21e-3 / 2.0, 0.0],
        [-np.sqrt(3.0 / 5.0) * 21e-3 / 2.0, 0.0],
    ],
    float,
).T
_MAG_WEIGHTS = np.array(
    [16.0 / 81.0, 25.0 / 324.0, 25.0 / 324.0, 25.0 / 324.0, 25.0 / 324.0]
    + [10.0 / 81.0] * 4,
    float,
)


def _safe_column_norms(data):
    norms = np.sqrt(np.sum(np.abs(data) ** 2, axis=0))
    norms[~np.isfinite(norms) | (norms == 0)] = 1.0
    return norms


def _condition_msss_columns(basis, normalized, *, label):
    norms = np.sqrt(np.sum(np.abs(basis) ** 2, axis=0))
    finite = np.isfinite(norms)
    if not np.any(finite):
        raise ValueError(f"{label} basis has no finite columns.")
    ref = float(np.max(norms[finite]))
    keep = finite & (norms >= ref * _MSSS_MIN_REL_NORM)
    dropped = int(np.sum(~keep))
    if dropped:
        logger.info("mSSS dropped %d numerically unstable %s columns", dropped, label)
    if not np.any(keep):
        raise ValueError(f"{label} basis is numerically singular for the current sensor geometry.")
    return basis[:, keep], normalized[:, keep], keep


def _get_msss_sensor_geometry(info, *, coord_frame="meg"):
    coord_frame = _normalize_origin_frame(coord_frame)
    target_frame = FIFF.FIFFV_COORD_DEVICE if coord_frame == "meg" else FIFF.FIFFV_COORD_HEAD
    dev_head_t = _get_origin_trans(info, "head")
    head_dev_t = invert_transform(dev_head_t)
    pos = []
    ex = []
    ey = []
    ez = []
    bad_coils = []
    bad_frames = []
    bad_locs = []
    for ch in info["chs"]:
        if ch["coil_type"] not in _AMM_SUPPORTED_COILS:
            bad_coils.append(ch["ch_name"])
            continue
        if ch["coord_frame"] not in _AMM_SUPPORTED_FRAMES:
            bad_frames.append(ch["ch_name"])
            continue
        loc = ch["loc"][:12].astype(float)
        if not np.isfinite(loc).all():
            bad_locs.append(ch["ch_name"])
            continue
        this_pos = loc[:3]
        this_ex = loc[3:6]
        this_ey = loc[6:9]
        this_ez = loc[9:12]
        norms = [np.linalg.norm(vec) for vec in (this_ex, this_ey, this_ez)]
        if any(norm == 0 for norm in norms):
            bad_locs.append(ch["ch_name"])
            continue
        if ch["coord_frame"] != target_frame:
            if ch["coord_frame"] == FIFF.FIFFV_COORD_DEVICE and target_frame == FIFF.FIFFV_COORD_HEAD:
                use_trans = dev_head_t
            elif ch["coord_frame"] == FIFF.FIFFV_COORD_HEAD and target_frame == FIFF.FIFFV_COORD_DEVICE:
                use_trans = head_dev_t
            else:
                bad_frames.append(ch["ch_name"])
                continue
            this_pos = apply_trans(use_trans, this_pos)
            this_ex = apply_trans(use_trans, this_ex, move=False)
            this_ey = apply_trans(use_trans, this_ey, move=False)
            this_ez = apply_trans(use_trans, this_ez, move=False)
        pos.append(this_pos)
        ex.append(this_ex / np.linalg.norm(this_ex))
        ey.append(this_ey / np.linalg.norm(this_ey))
        ez.append(this_ez / np.linalg.norm(this_ez))
    if bad_coils:
        raise ValueError(
            "mSSS currently supports OPM channels with point-like magnetometer "
            f"geometry only. Unsupported channels: {bad_coils}"
        )
    if bad_frames:
        raise ValueError(
            "mSSS requires MEG channels in device or head coordinates. Bad channels: "
            f"{bad_frames}"
        )
    if bad_locs:
        raise ValueError(
            "mSSS requires finite sensor positions and local axes. Bad channels: "
            f"{bad_locs}"
        )
    return np.array(pos, float), np.array(ex, float), np.array(ey, float), np.array(ez, float)


def _as_origins(origins, *, origin_frame, pos=None):
    origin_frame = _normalize_origin_frame(origin_frame)
    if isinstance(origins, str):
        _check_option("origins", origins, ("optimize",))
        return origins, "optimize", origin_frame
    origins = np.asarray(origins, float)
    if origins.shape != (2, 3):
        raise ValueError("origins must be 'optimize' or an array of shape (2, 3).")
    if not np.isfinite(origins).all():
        raise ValueError("origins must be finite.")
    return origins, "explicit", origin_frame


def _check_surface(surf, name):
    if not isinstance(surf, dict) or "rr" not in surf or "tris" not in surf:
        raise TypeError(f"{name} must be a surface dict with 'rr' and 'tris' entries.")
    rr = np.asarray(surf["rr"], float)
    tris = np.asarray(surf["tris"], int)
    if rr.ndim != 2 or rr.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"{name} must contain rr[:, 3] and tris[:, 3].")
    return dict(rr=rr, tris=tris)


def _sphere_cost(centers, *, scalp_rr, inside_scalp, inner_rr, inner_vox):
    centers = np.asarray(centers, float).reshape(-1, 3)
    radii = np.maximum(scalp_rr.query(centers)[0] - inner_vox["min_distance"], 0.0)
    mask = None
    for center, radius in zip(centers, radii):
        if not (radius and inside_scalp(center[np.newaxis, :])[0]):
            continue
        this_mask = np.linalg.norm(inner_vox["rr"] - center, axis=1) <= radius
        mask = this_mask if mask is None else (mask | this_mask)
    resid = inner_vox["volume"]
    if mask is not None:
        resid -= np.sum(mask) * inner_vox["vox_to_m3"]
    return float(resid)


def _sphere_constraints(centers, *, scalp_rr, inside_scalp, min_distance):
    centers = np.asarray(centers, float).reshape(-1, 3)
    sign = np.array([2.0 * inside_scalp(center[np.newaxis, :])[0] - 1.0 for center in centers], float)
    return sign * scalp_rr.query(centers)[0] - min_distance


@verbose
def optimize_msss_origins(
    inst,
    scalp_surf,
    inner_skull_surf,
    picks="meg",
    exclude="bads",
    *,
    min_distance=2e-3,
    out_frame="head",
    verbose=None,
):
    """Optimize two mSSS origins using scalp and inner-skull surfaces."""
    info = inst.info if isinstance(inst, BaseRaw) else inst
    _validate_type(info, (dict,), "inst/info")
    _check_option("out_frame", _normalize_origin_frame(out_frame), ("meg", "head"))
    _ = _picks_to_idx(info, picks, none="meg", exclude=exclude, with_ref_meg=False)
    scalp = _check_surface(scalp_surf, "scalp_surf")
    inner = _check_surface(inner_skull_surf, "inner_skull_surf")
    inside_scalp = _CheckInside(scalp, mode="old")
    inside_inner = _CheckInside(inner, mode="old")
    inner_rr = inner["rr"]
    inner_rr = inner_rr[inside_inner(inner_rr)]
    vox_to_m3 = 1e-9
    inner_vox = dict(
        rr=inner_rr,
        volume=float(len(inner_rr) * vox_to_m3),
        vox_to_m3=vox_to_m3,
        min_distance=float(min_distance),
    )
    scalp_tree = KDTree(scalp["rr"])
    naive_center = np.mean(inner["rr"], axis=0)
    x0_one = fmin_cobyla(
        lambda x: _sphere_cost(
            x, scalp_rr=scalp_tree, inside_scalp=inside_scalp, inner_rr=inner["rr"], inner_vox=inner_vox
        ),
        naive_center,
        [
            lambda x: _sphere_constraints(
                x, scalp_rr=scalp_tree, inside_scalp=inside_scalp, min_distance=min_distance
            )
        ],
        rhobeg=1e-2,
        rhoend=1e-4,
        disp=0,
    )
    x0_two = np.concatenate([x0_one, naive_center])
    out = fmin_cobyla(
        lambda x: _sphere_cost(
            x, scalp_rr=scalp_tree, inside_scalp=inside_scalp, inner_rr=inner["rr"], inner_vox=inner_vox
        ),
        x0_two,
        [
            lambda x: _sphere_constraints(
                x, scalp_rr=scalp_tree, inside_scalp=inside_scalp, min_distance=min_distance
            )
        ],
        rhobeg=1e-2,
        rhoend=1e-4,
        disp=0,
    ).reshape(2, 3)
    if _normalize_origin_frame(out_frame) == "head":
        return out
    head_dev_t = invert_transform(_get_origin_trans(info, "head"))
    return apply_trans(head_dev_t, out)


def _complex_spharm(theta, phi, degree, order):
    abs_order = abs(order)
    scale = np.sqrt(
        (2 * degree + 1)
        * factorial(degree - abs_order)
        / (4 * np.pi * factorial(degree + abs_order))
    )
    val = scale * lpmv(abs_order, degree, np.cos(theta))
    if order < 0:
        val *= (-1) ** order
    return val * np.exp(1j * order * phi)


def _scale_signed(degree, order):
    return (-1) ** order * np.sqrt(
        (2 * degree + 1) * factorial(degree - order) / (4 * np.pi * factorial(degree + order))
    )


def _vsh_modified(theta, phi, degree, order, *, regular):
    scale_sph = _scale_signed(degree, order)
    y = _complex_spharm(theta, phi, degree, order)
    if order > -degree:
        yminus = _complex_spharm(theta, phi, degree, order - 1)
        scale_minus = 1.0 / _scale_signed(degree, order - 1)
    else:
        yminus = 0.0
        scale_minus = 0.0
    if order < degree:
        yplus = _complex_spharm(theta, phi, degree, order + 1)
        scale_plus = 1.0 / _scale_signed(degree, order + 1)
    else:
        yplus = 0.0
        scale_plus = 0.0
    d_y = 0.5 * scale_sph * (
        (degree + order) * (degree - order + 1) * scale_minus * yminus * np.exp(1j * phi)
        - scale_plus * yplus * np.exp(-1j * phi)
    )
    sin_theta = np.sin(theta)
    if sin_theta == 0:
        sin_theta = np.finfo(float).eps
    radial = degree * y if regular else -(degree + 1) * y
    return np.array([radial, d_y, 1j * order * y / sin_theta], complex)


def _sin_vsh_response(position, ex, ey, ez, degree, order, *, origin):
    resp = np.zeros((_MAG_D.shape[1], 3), complex)
    base = np.asarray(position, float) - np.asarray(origin, float)
    for idx in range(_MAG_D.shape[1]):
        r_this = base + _MAG_D[0, idx] * ex + _MAG_D[1, idx] * ey
        radius = np.linalg.norm(r_this)
        theta = np.arccos(np.clip(r_this[2] / radius, -1.0, 1.0))
        phi = np.arctan2(r_this[1], r_this[0])
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)
        vsh = np.conjugate(_vsh_modified(theta, phi, degree, order, regular=False))
        sph = vsh / radius ** (degree + 2)
        resp[idx, 0] = sph[0] * sin_theta * cos_phi + sph[1] * cos_theta * cos_phi - sph[2] * sin_phi
        resp[idx, 1] = sph[0] * sin_theta * sin_phi + sph[1] * cos_theta * sin_phi + sph[2] * cos_phi
        resp[idx, 2] = sph[0] * cos_theta - sph[1] * sin_theta
    field = resp.T @ _MAG_WEIGHTS
    return -_MU0 * np.vdot(field, ez)


def _sout_vsh_response(position, ex, ey, ez, degree, order, *, origin):
    resp = np.zeros((_MAG_D.shape[1], 3), complex)
    base = np.asarray(position, float) - np.asarray(origin, float)
    for idx in range(_MAG_D.shape[1]):
        r_this = base + _MAG_D[0, idx] * ex + _MAG_D[1, idx] * ey
        radius = np.linalg.norm(r_this)
        theta = np.arccos(np.clip(r_this[2] / radius, -1.0, 1.0))
        phi = np.arctan2(r_this[1], r_this[0])
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)
        vsh = np.conjugate(_vsh_modified(theta, phi, degree, order, regular=True))
        sph = vsh * radius ** (degree - 1)
        resp[idx, 0] = sph[0] * sin_theta * cos_phi + sph[1] * cos_theta * cos_phi - sph[2] * sin_phi
        resp[idx, 1] = sph[0] * sin_theta * sin_phi + sph[1] * cos_theta * sin_phi + sph[2] * cos_phi
        resp[idx, 2] = sph[0] * cos_theta - sph[1] * sin_theta
    field = resp.T @ _MAG_WEIGHTS
    return -_MU0 * np.vdot(field, ez)


def _vsh_basis(pos, ex, ey, ez, order, *, regular, origin):
    basis = np.zeros((len(pos), order**2 + 2 * order), complex)
    for ch in range(len(pos)):
        count = 0
        for degree in range(1, order + 1):
            for m in range(-degree, degree + 1):
                if regular:
                    basis[ch, count] = _sout_vsh_response(
                        pos[ch], ex[ch], ey[ch], ez[ch], degree, m, origin=origin
                    )
                else:
                    basis[ch, count] = _sin_vsh_response(
                        pos[ch], ex[ch], ey[ch], ez[ch], degree, m, origin=origin
                    )
                count += 1
    basis *= 100.0
    norms = _safe_column_norms(basis)
    return basis, basis / norms[np.newaxis, :]


def _sin_vsh_basis(pos, ex, ey, ez, order, *, origin):
    return _vsh_basis(pos, ex, ey, ez, order, regular=False, origin=origin)


def _sout_vsh_basis(pos, ex, ey, ez, order, *, origin):
    return _vsh_basis(pos, ex, ey, ez, order, regular=True, origin=origin)


def _resolve_msss_origins(info, *, origins, origin_frame, scalp_surf, inner_skull_surf):
    origins, origin_mode, origin_frame = _as_origins(origins, origin_frame=origin_frame)
    if isinstance(origins, str):
        if scalp_surf is None or inner_skull_surf is None:
            raise ValueError(
                "origins='optimize' requires both scalp_surf and inner_skull_surf."
            )
        origins = optimize_msss_origins(
            info,
            scalp_surf,
            inner_skull_surf,
            out_frame=origin_frame,
        )
    return np.asarray(origins, float), origin_mode, origin_frame


def _system_origin(info, *, coord_frame):
    coord_frame = _normalize_origin_frame(coord_frame)
    if coord_frame == "meg":
        return np.zeros(3)
    return apply_trans(_get_origin_trans(info, "head"), np.zeros(3))


def _get_msss_operator(projector, ch_names=None):
    _validate_type(projector, OPMSSSProjector, "projector")
    if projector.method != "msss":
        raise ValueError(f"Expected an mSSS projector, got {projector.method!r}.")
    return projector.reordered(projector.ch_names if ch_names is None else ch_names)


def _compute_msss_model(
    info,
    *,
    int_order,
    ext_order,
    origins,
    origin_frame="meg",
    threshold=0.005,
    scalp_surf=None,
    inner_skull_surf=None,
):
    if not (0 < threshold <= 1):
        raise ValueError("threshold must be in (0, 1].")
    origin_frame = _normalize_origin_frame(origin_frame)
    pos, ex, ey, ez = _get_msss_sensor_geometry(info, coord_frame=origin_frame)
    origins, origin_mode, origin_frame = _resolve_msss_origins(
        info,
        origins=origins,
        origin_frame=origin_frame,
        scalp_surf=scalp_surf,
        inner_skull_surf=inner_skull_surf,
    )
    sin1, snin1 = _sin_vsh_basis(pos, ex, ey, ez, int_order, origin=origins[0])
    sin2, snin2 = _sin_vsh_basis(pos, ex, ey, ez, int_order, origin=origins[1])
    u, svals_in, _ = svd(np.concatenate([snin1, snin2], axis=1), full_matrices=False)
    keep = svals_in / svals_in[0] >= threshold
    snin = u[:, keep]
    sout_origin = _system_origin(info, coord_frame=origin_frame)
    sout, snout = _sout_vsh_basis(pos, ex, ey, ez, ext_order, origin=sout_origin)
    sout, snout, sout_keep = _condition_msss_columns(sout, snout, label="external")
    full = np.concatenate([snin, snout], axis=1)
    svals = svd(full, full_matrices=False, compute_uv=False)
    tol = np.finfo(float).eps * max(full.shape) * (svals[0] if svals.size else 1.0)
    rank, cond = _rank_and_cond(svals, tol)
    logger.info("mSSS selected %d channels", info["nchan"])
    logger.info("mSSS design rank: %d", rank)
    logger.info("mSSS design condition number: %.6g", cond)
    recon = np.concatenate([snin, np.zeros((info["nchan"], snout.shape[1]))], axis=1)
    projector = np.real_if_close(recon @ pinv(full), tol=1000)
    if np.iscomplexobj(projector):
        raise ValueError(
            "mSSS projector has a non-negligible imaginary component; "
            "this sensor geometry is not supported by the current real-valued raw workflow."
        )
    projector = np.asarray(projector, float)
    return dict(
        pos=pos,
        ex=ex,
        ey=ey,
        ez=ez,
        sin1=sin1,
        sin2=sin2,
        snin1=snin1,
        snin2=snin2,
        snin=snin,
        sout=sout,
        snout=snout,
        snout_keep=sout_keep,
        full=full,
        projector=projector,
        rank=rank,
        cond=cond,
        origins=origins,
        origin_mode=origin_mode,
        origin_frame=origin_frame,
        threshold=float(threshold),
    )


@verbose
def compute_proj_msss(
    info,
    int_order=8,
    ext_order=3,
    picks="meg",
    exclude="bads",
    *,
    origins="optimize",
    origin_frame="meg",
    threshold=0.005,
    scalp_surf=None,
    inner_skull_surf=None,
    verbose=None,
):
    """Generate the mSSS projector for OPM MEG data."""
    picks = _resolve_opm_picks(info, picks, exclude, interpolate_bads=False)
    info = pick_info(info, picks)
    model = _compute_msss_model(
        info,
        int_order=int_order,
        ext_order=ext_order,
        origins=origins,
        origin_frame=origin_frame,
        threshold=threshold,
        scalp_surf=scalp_surf,
        inner_skull_surf=inner_skull_surf,
    )
    projector = OPMSSSProjector(
        method="msss",
        operator=model["projector"],
        ch_names=tuple(info["ch_names"]),
        params=dict(
            int_order=int(int_order),
            ext_order=int(ext_order),
            threshold=float(threshold),
            origin_mode=str(model["origin_mode"]),
            origin_frame=str(model["origin_frame"]),
            origins=np.asarray(model["origins"], float).tolist(),
        ),
    )
    return projector


@verbose
def multiorigin_signal_space_separation(
    raw,
    int_order=8,
    ext_order=3,
    picks="meg",
    exclude="bads",
    *,
    origins="optimize",
    origin_frame="meg",
    threshold=0.005,
    scalp_surf=None,
    inner_skull_surf=None,
    copy=True,
    verbose=None,
):
    """Apply multiorigin SSS to OPM MEG data.

    mSSS can only be applied once to a raw object.
    """
    _validate_type(raw, BaseRaw, "raw")
    _check_no_opmsss_method(raw.info, "msss")
    raw_sss = raw.copy() if copy else raw
    raw_sss.load_data()
    picks = _resolve_opm_picks(raw_sss.info, picks, exclude, interpolate_bads=False)
    info = pick_info(raw_sss.info, picks)
    model = _compute_msss_model(
        info,
        int_order=int_order,
        ext_order=ext_order,
        origins=origins,
        origin_frame=origin_frame,
        threshold=threshold,
        scalp_surf=scalp_surf,
        inner_skull_surf=inner_skull_surf,
    )
    projector = OPMSSSProjector(
        method="msss",
        operator=model["projector"],
        ch_names=tuple(info["ch_names"]),
        params=dict(
            int_order=int(int_order),
            ext_order=int(ext_order),
            threshold=float(threshold),
            origin_mode=str(model["origin_mode"]),
            origin_frame=str(model["origin_frame"]),
            origins=np.asarray(model["origins"], float).tolist(),
        ),
    )
    raw_sss._data[picks] = model["projector"] @ raw_sss.get_data(picks=picks)
    with raw_sss.info._unlock():
        _mark_opmsss_method(raw_sss.info, "msss")
    raw_sss._projector = None
    return raw_sss, projector


@verbose
def apply_msss_to_forward(forward, projector, *, copy=True, verbose=None):
    """Apply an mSSS spatial operator to a forward model."""
    _validate_type(forward, Forward, "forward")
    _validate_type(projector, OPMSSSProjector, "projector")
    if projector.method != "msss":
        raise ValueError(f"Expected an mSSS projector, got {projector.method!r}.")
    return projector.apply_to_forward(forward, copy=copy)


__all__ = (
    "apply_msss_to_forward",
    "compute_proj_msss",
    "multiorigin_signal_space_separation",
    "optimize_msss_origins",
    "_compute_msss_model",
    "_get_msss_operator",
    "_get_msss_sensor_geometry",
    "_sin_vsh_basis",
    "_sout_vsh_basis",
    "_vsh_basis",
)
