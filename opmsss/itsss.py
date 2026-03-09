# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

from copy import deepcopy
from math import factorial

import numpy as np
from scipy.linalg import orth, pinv, svd

from mne._fiff.pick import _picks_to_idx, pick_info
from mne._fiff.proj import Projection
from mne.forward.forward import Forward
from mne.io import BaseRaw
from mne.utils import _check_option, _validate_type, logger, verbose, warn

from .amm import (
    _check_origin,
    _check_no_existing_method_proj,
    _get_amm_sensor_geometry,
    _get_active_projector,
    _get_active_projector_excluding,
    _good_mask_from_bads,
    _log_reconstructed_meg_bads,
    _normalize_origin_frame,
    _orth_projector_basis,
    _plm,
    _rank_and_cond,
    _require_active_method_proj,
    _reset_selected_meg_bads,
    _resolve_opm_picks,
)

_ITSSS_PROJ_PREFIX = "itSSS:"


def _safe_norms(data):
    norms = np.linalg.norm(data, axis=0)
    norms[~np.isfinite(norms) | (norms == 0)] = 1.0
    return norms


def _as_origin(origin, origin_frame, pos=None):
    origin = _check_origin(origin)
    origin_frame = _normalize_origin_frame(origin_frame)
    if isinstance(origin, str):
        if pos is None:
            raise ValueError("pos must be provided when origin='auto'.")
        return np.mean(np.asarray(pos, float), axis=0), "auto", origin_frame
    return np.asarray(origin, float), "fixed", origin_frame


def _itsss_plm(x, degree, order):
    return _plm(x, degree, order)


def _itsss_slm(v, order):
    x, y, z = v.T
    r = np.sqrt(np.sum(v**2, axis=1))
    zr = np.divide(z, r, out=np.zeros_like(z), where=r != 0)
    n_basis = order**2 + 2 * order
    slm = np.zeros((len(v), n_basis), dtype=float)
    count = 0
    angle = np.arctan2(y, x)
    for degree in range(1, order + 1):
        for m in range(-degree, degree + 1):
            abs_m = abs(m)
            scale = (-1) ** m * np.sqrt(
                (2 * degree + 1)
                / (2 * np.pi)
                * factorial(degree - abs_m)
                / factorial(degree + abs_m)
            )
            if m < 0:
                leg = _itsss_plm(zr, degree, abs_m)
                slm[:, count] = scale * leg * np.sin(abs_m * angle)
            elif m == 0:
                leg = _itsss_plm(zr, degree, 0)
                slm[:, count] = np.sqrt((2 * degree + 1) / (4 * np.pi)) * leg
            else:
                leg = _itsss_plm(zr, degree, m)
                slm[:, count] = scale * leg * np.cos(m * angle)
            count += 1
    return slm


def _itsss_dplm(v, degree, order):
    x, y, z = v.T
    xy2 = x**2 + y**2
    r = np.sqrt(xy2 + z**2)
    base = (-1) ** order * 2**degree
    xlm = np.zeros_like(x, dtype=float)
    ylm = np.zeros_like(y, dtype=float)
    zlm = np.zeros_like(z, dtype=float)
    for k in range(order, degree + 1):
        tmp = (degree + k - 1) / 2 - np.arange(degree)
        val = np.prod(tmp) if degree > 0 else 1.0
        vals2 = np.prod(degree - np.arange(k)) if k > 0 else 1.0
        coeff = (
            factorial(k)
            / factorial(k - order)
            * vals2
            / factorial(k)
            * val
            / factorial(degree)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            numx = (
                -x * z ** (k - order) * (k - order) * xy2 ** (order / 2)
                + order * x * z ** (k - order + 2) * xy2 ** ((order - 2) / 2)
            )
            numy = (
                -y * z ** (k - order) * (k - order) * xy2 ** (order / 2)
                + order * y * z ** (k - order + 2) * xy2 ** ((order - 2) / 2)
            )
            numz = (
                z ** (k - order - 1) * (k - order) * xy2 ** ((order + 2) / 2)
                - order * z ** (k - order + 1) * xy2 ** (order / 2)
            )
            denom = r ** (2 + k)
            xlm += base * coeff * np.nan_to_num(numx / denom)
            ylm += base * coeff * np.nan_to_num(numy / denom)
            zlm += base * coeff * np.nan_to_num(numz / denom)
    return xlm, ylm, zlm


def _itsss_vslm(pos, ori, order, *, regular, origin=None, scale=True):
    pos = np.asarray(pos, float)
    ori = np.asarray(ori, float)
    origin = np.zeros(3) if origin is None else np.asarray(origin, float)
    v = pos - origin[np.newaxis, :]
    if scale:
        sc = float(np.max(np.sqrt(np.sum(v**2, axis=1))))
        if sc == 0:
            raise ValueError("Sensor positions collapse to the origin after applying origin.")
        v = v / sc
    x, y, z = v.T
    nx, ny, nz = ori.T
    n_basis = order**2 + 2 * order
    r = np.sqrt(x**2 + y**2 + z**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = np.divide(x, x**2 + y**2, out=np.zeros_like(x), where=(x**2 + y**2) != 0)
        yx = np.divide(y, x**2 + y**2, out=np.zeros_like(y), where=(x**2 + y**2) != 0)
    angle = np.arctan2(y, x)
    slm = _itsss_slm(v, order)
    slmdx = np.zeros((len(v), n_basis), dtype=float)
    slmdy = np.zeros_like(slmdx)
    slmdz = np.zeros_like(slmdx)
    count = 0
    zr = np.divide(z, r, out=np.zeros_like(z), where=r != 0)
    for degree in range(1, order + 1):
        for m in range(-degree, degree + 1):
            abs_m = abs(m)
            scale_m = (-1) ** m * np.sqrt(
                (2 * degree + 1)
                / (2 * np.pi)
                * factorial(degree - abs_m)
                / factorial(degree + abs_m)
            )
            leg = _itsss_plm(zr, degree, abs_m)
            xlm, ylm, zlm = _itsss_dplm(v, degree, abs_m)
            xlm = np.nan_to_num(xlm)
            ylm = np.nan_to_num(ylm)
            zlm = np.nan_to_num(zlm)
            if m < 0:
                um = abs_m * angle
                t1 = np.nan_to_num(scale_m * np.sin(um) * zlm)
                t2 = np.nan_to_num(scale_m * leg * abs_m * np.cos(um) * xy + scale_m * np.sin(um) * ylm)
                t3 = np.nan_to_num(-scale_m * leg * abs_m * np.cos(um) * yx + scale_m * np.sin(um) * xlm)
            elif m == 0:
                scale_0 = np.sqrt((2 * degree + 1) / (4 * np.pi))
                t1 = np.nan_to_num(scale_0 * zlm)
                t2 = np.nan_to_num(scale_0 * ylm)
                t3 = np.nan_to_num(scale_0 * xlm)
            else:
                u = m * angle
                t1 = np.nan_to_num(scale_m * np.cos(u) * zlm)
                t2 = np.nan_to_num(-scale_m * leg * m * np.sin(u) * xy + scale_m * np.cos(u) * ylm)
                t3 = np.nan_to_num(scale_m * leg * m * np.sin(u) * yx + scale_m * np.cos(u) * xlm)
            if regular:
                with np.errstate(divide="ignore", invalid="ignore"):
                    slmdz[:, count] = np.nan_to_num(t1 * r**degree + degree * z * slm[:, count] * r ** (degree - 2))
                    slmdy[:, count] = np.nan_to_num(t2 * r**degree + degree * y * slm[:, count] * r ** (degree - 2))
                    slmdx[:, count] = np.nan_to_num(t3 * r**degree + degree * x * slm[:, count] * r ** (degree - 2))
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    slmdz[:, count] = np.nan_to_num(
                        t1 / r ** (degree + 1) - (degree + 1) * z * slm[:, count] / r ** (degree + 3)
                    )
                    slmdy[:, count] = np.nan_to_num(
                        t2 / r ** (degree + 1) - (degree + 1) * y * slm[:, count] / r ** (degree + 3)
                    )
                    slmdx[:, count] = np.nan_to_num(
                        t3 / r ** (degree + 1) - (degree + 1) * x * slm[:, count] / r ** (degree + 3)
                    )
            count += 1
    vslm = slmdz * nz[:, np.newaxis] + slmdy * ny[:, np.newaxis] + slmdx * nx[:, np.newaxis]
    return np.nan_to_num(vslm)


def _itsss_order_indices(int_order, ext_order):
    dim_in = (int_order + 1) ** 2 - 1
    dim_out = (ext_order + 1) ** 2 - 1
    outer = np.arange(dim_in, dim_in + dim_out)
    indices = []
    for degree in range(1, int_order + 1):
        inner = np.arange(degree**2 - 1, (degree + 1) ** 2 - 1)
        indices.append(np.concatenate([inner, outer]))
    return indices, dim_in, dim_out


def _x_iterative(sn, phi, int_order, ext_order, n_iter=5):
    if int_order < ext_order:
        raise ValueError("int_order must be at least as large as ext_order.")
    nsamp = phi.shape[1]
    indices, _, _ = _itsss_order_indices(int_order, ext_order)
    x = np.zeros((sn.shape[1], nsamp), dtype=float)
    p_s = [pinv(sn[:, inds]) for inds in indices]
    for _ in range(n_iter):
        for inds, p_sub in zip(indices, p_s):
            x[inds, :] = 0.0
            x_sub = p_sub @ (phi - sn @ x)
            x[inds, :] = x_sub
    return x


def _extract_itsss_components(model, phi, *, good_mask=None):
    if good_mask is None:
        fit_sn = model["sn"]
        fit_phi = phi
    else:
        good_mask = np.asarray(good_mask, bool)
        fit_sn = model["sn"][good_mask]
        fit_phi = phi[good_mask]
    x_norm = _x_iterative(
        fit_sn,
        fit_phi,
        model["int_order"],
        model["ext_order"],
        n_iter=model["n_iter"],
    )
    x = x_norm / model["col_norms"][:, np.newaxis]
    xin = x[: model["dim_in"]]
    xout = x[model["dim_in"] :]
    phi_in = model["sin"] @ xin
    phi_out = model["sout"] @ xout
    phi_rec = model["s"] @ x
    return x_norm, x, xin, xout, phi_in, phi_out, phi_rec


def _itsss_temporal_tsss(phi, phi_in, phi_out, *, corr_limit, mode):
    if corr_limit >= 1.0:
        return phi_in, 0
    _check_option("mode", mode, ("paper", "matlab"))
    if mode == "paper":
        warn(
            "itSSS temporal extension follows the effective MATLAB reference "
            "(inner=phi_in). The paper does not specify a distinct temporal "
            "tSSS algorithm, and the residual-based branch does not produce a "
            "denoised output on the sample datasets.",
        )
    inner = phi_in
    o_inner = orth(inner.T)
    o_outer = orth(phi_out.T)
    if o_inner.size == 0 or o_outer.size == 0:
        return inner, 0
    _, s, z = svd(o_inner.T @ o_outer, full_matrices=False)
    mask = s > corr_limit
    if not np.any(mask):
        return inner, 0
    noise = o_outer @ z.T
    noise_vec = noise[:, mask]
    beta = noise_vec.T @ inner.T
    mod = noise_vec @ beta
    return inner - mod.T, int(np.sum(mask))


def _build_itsss_projection(info, operator, *, int_order, ext_order, n_iter, mode, origin_mode, origin_frame):
    basis = _orth_projector_basis(operator)
    proj_data = dict(
        col_names=info["ch_names"],
        row_names=None,
        data=basis,
        ncol=info["nchan"],
        nrow=basis.shape[0],
        itsss_operator=operator.copy(),
    )
    return Projection(
        active=False,
        data=proj_data,
        desc=(
            f"{_ITSSS_PROJ_PREFIX} int={int_order} ext={ext_order} n_iter={n_iter} "
            f"mode={mode} origin={origin_mode} frame={origin_frame}"
        ),
    )


def _get_itsss_proj(info):
    projs = [proj for proj in info["projs"] if proj["desc"].startswith(_ITSSS_PROJ_PREFIX)]
    if len(projs) != 1:
        raise ValueError(
            "Expected exactly one itSSS projector in info['projs'], "
            f"found {len(projs)}."
        )
    return deepcopy(projs[0])


def _get_itsss_operator(proj, ch_names=None):
    operator = np.array(proj["data"].get("itsss_operator"), float)
    proj_names = proj["data"]["col_names"]
    if operator.shape != (len(proj_names), len(proj_names)):
        raise ValueError("Stored itSSS operator shape does not match projector channel names.")
    if ch_names is None or proj_names == list(ch_names):
        return operator
    name_to_idx = {name: idx for idx, name in enumerate(proj_names)}
    try:
        order = [name_to_idx[name] for name in ch_names]
    except KeyError as exc:
        raise ValueError(f"Channel {exc.args[0]!r} missing from stored itSSS operator.") from exc
    return operator[np.ix_(order, order)]

def _compute_itsss_model(
    info,
    *,
    int_order,
    ext_order,
    n_iter=5,
    mode="paper",
    origin="auto",
    origin_frame="meg",
    interpolate_bads=False,
):
    _check_option("mode", mode, ("paper", "matlab"))
    if int_order < ext_order:
        raise ValueError("int_order must be at least as large as ext_order.")
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1.")
    origin_frame = _normalize_origin_frame(origin_frame)
    pos, ori = _get_amm_sensor_geometry(info, coord_frame=origin_frame)
    origin, origin_mode, origin_frame = _as_origin(origin, origin_frame, pos=pos)
    good_mask = _good_mask_from_bads(info)
    if interpolate_bads and not np.any(good_mask):
        raise ValueError("All picked MEG channels are marked bad; cannot fit harmonics.")
    n_dims = (int_order + 1) ** 2 + (ext_order + 1) ** 2 - 2
    n_fit = int(np.sum(good_mask)) if interpolate_bads else info["nchan"]
    if n_dims > n_fit:
        raise ValueError(
            "Not enough good channel dimensions for requested int_order/ext_order: "
            f"{n_dims} basis vectors for {n_fit} fitting channels."
        )
    sin = _itsss_vslm(pos, ori, int_order, regular=False, origin=origin)
    sout = _itsss_vslm(pos, ori, ext_order, regular=True, origin=origin)
    s = np.concatenate([sin, sout], axis=1)
    col_norms = _safe_norms(s)
    sn = s / col_norms[np.newaxis, :]
    svals = svd(sn, full_matrices=False, compute_uv=False)
    tol = np.finfo(float).eps * max(sn.shape) * (svals[0] if svals.size else 1.0)
    rank, cond = _rank_and_cond(svals, tol)
    logger.info("itSSS selected %d channels", info["nchan"])
    logger.info("itSSS design rank: %d", rank)
    logger.info("itSSS design condition number: %.6g", cond)
    ident = np.eye(info["nchan"])
    _, x, xin, xout, phi_in, phi_out, _ = _extract_itsss_components(
        dict(
            sn=sn,
            s=s,
            sin=sin,
            sout=sout,
            col_norms=col_norms,
            int_order=int_order,
            ext_order=ext_order,
            n_iter=n_iter,
            dim_in=sin.shape[1],
        ),
        ident,
        good_mask=good_mask if interpolate_bads else None,
    )
    if interpolate_bads:
        _log_reconstructed_meg_bads(info)
    return dict(
        pos=pos,
        ori=ori,
        origin=origin,
        origin_mode=origin_mode,
        origin_frame=origin_frame,
        sin=sin,
        sout=sout,
        s=s,
        sn=sn,
        col_norms=col_norms,
        int_order=int_order,
        ext_order=ext_order,
        n_iter=n_iter,
        dim_in=sin.shape[1],
        dim_out=sout.shape[1],
        projector=phi_in,
        outer_projector=phi_out,
        projector_rank=rank,
        projector_condition=cond,
        x_identity=x,
        xin_identity=xin,
        xout_identity=xout,
        good_mask=good_mask,
        interpolate_bads=bool(interpolate_bads),
    )


def _make_itsss_projection(
    info,
    *,
    int_order,
    ext_order,
    n_iter=5,
    mode="paper",
    origin="auto",
    origin_frame="meg",
    interpolate_bads=False,
):
    model = _compute_itsss_model(
        info,
        int_order=int_order,
        ext_order=ext_order,
        n_iter=n_iter,
        mode=mode,
        origin=origin,
        origin_frame=origin_frame,
        interpolate_bads=interpolate_bads,
    )
    proj = _build_itsss_projection(
        info,
        model["projector"],
        int_order=int_order,
        ext_order=ext_order,
        n_iter=n_iter,
        mode=mode,
        origin_mode=model["origin_mode"],
        origin_frame=model["origin_frame"],
    )
    return proj, model


@verbose
def compute_proj_itsss(
    info,
    int_order=8,
    ext_order=3,
    picks="meg",
    exclude="bads",
    *,
    n_iter=5,
    mode="paper",
    origin="auto",
    origin_frame="meg",
    interpolate_bads=False,
    verbose=None,
):
    """Generate the spatial itSSS projector metadata for OPM MEG data."""
    picks = _resolve_opm_picks(
        info, picks, exclude, interpolate_bads=interpolate_bads
    )
    info = pick_info(info, picks)
    proj, _ = _make_itsss_projection(
        info,
        int_order=int_order,
        ext_order=ext_order,
        n_iter=n_iter,
        mode=mode,
        origin=origin,
        origin_frame=origin_frame,
        interpolate_bads=interpolate_bads,
    )
    return [proj]


@verbose
def iterated_signal_space_separation(
    raw,
    int_order=8,
    ext_order=3,
    corr_limit=1.0,
    picks="meg",
    exclude="bads",
    *,
    n_iter=5,
    mode="paper",
    origin="auto",
    origin_frame="meg",
    interpolate_bads=False,
    copy=True,
    verbose=None,
):
    """Apply spatial itSSS and optional temporal tSSS to OPM MEG data.

    When ``interpolate_bads=True``, the itSSS model is fit on good picked MEG
    channels, reconstructs picked MEG channels marked bad, and clears only
    those reconstructed MEG channels from ``raw.info['bads']``. itSSS can only
    be applied once to a raw object. The temporal extension follows the
    effective MATLAB reference implementation (`inner=phi_in`); ``mode`` is
    retained for compatibility and future spatial divergences.
    """
    _validate_type(raw, BaseRaw, "raw")
    _check_option("mode", mode, ("paper", "matlab"))
    if not (0 <= corr_limit <= 1):
        raise ValueError("corr_limit must be between 0 and 1.")
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1.")
    raw_sss = raw.copy() if copy else raw
    raw_sss.load_data()
    _check_no_existing_method_proj(raw_sss.info, _ITSSS_PROJ_PREFIX, "itSSS")
    picks = _resolve_opm_picks(
        raw_sss.info, picks, exclude, interpolate_bads=interpolate_bads
    )
    info = pick_info(raw_sss.info, picks)
    proj, model = _make_itsss_projection(
        info,
        int_order=int_order,
        ext_order=ext_order,
        n_iter=n_iter,
        mode=mode,
        origin=origin,
        origin_frame=origin_frame,
        interpolate_bads=interpolate_bads,
    )
    picked = raw_sss.get_data(picks=picks)
    _, _, _, _, phi_in, phi_out, _ = _extract_itsss_components(
        model,
        picked,
        good_mask=model["good_mask"] if interpolate_bads else None,
    )
    projected = phi_in
    removed = 0
    if corr_limit < 1.0:
        projected, removed = _itsss_temporal_tsss(
            picked,
            phi_in,
            phi_out,
            corr_limit=corr_limit,
            mode=mode,
        )
        logger.info("itSSS temporal tSSS removed %d canonical components", removed)
    else:
        logger.info("itSSS temporal tSSS disabled")
    raw_sss._data[picks] = projected
    proj["active"] = True
    with raw_sss.info._unlock():
        raw_sss.info["projs"].append(proj)
        if interpolate_bads:
            _reset_selected_meg_bads(raw_sss.info, info["ch_names"])
    # The exact itSSS spatial operator is oblique, so keep it in projection
    # metadata and avoid asking MNE to reconstruct it as orthogonal SSP.
    raw_sss._projector = _get_active_projector_excluding(raw_sss.info, _ITSSS_PROJ_PREFIX)
    return raw_sss


@verbose
def apply_itsss_to_forward(forward, raw, *, copy=True, verbose=None):
    """Apply the stored active itSSS spatial operator to a forward model."""
    _validate_type(forward, Forward, "forward")
    _validate_type(raw, BaseRaw, "raw")
    fwd = forward.copy() if copy else forward
    raw_out = raw.copy() if copy else raw
    proj = _get_itsss_proj(raw_out.info)
    _require_active_method_proj(proj, "itSSS")
    operator = _get_itsss_operator(proj, fwd["sol"]["row_names"])
    fwd["sol"]["data"] = operator @ fwd["sol"]["data"]
    fwd["_orig_sol"] = operator @ fwd["_orig_sol"]
    if fwd["sol_grad"] is not None:
        fwd["sol_grad"]["data"] = operator @ fwd["sol_grad"]["data"]
        fwd["_orig_sol_grad"] = operator @ fwd["_orig_sol_grad"]
    with raw_out.info._unlock():
        raw_out.info["projs"] = [
            item for item in raw_out.info["projs"] if not item["desc"].startswith(_ITSSS_PROJ_PREFIX)
        ]
    raw_out._projector = _get_active_projector(raw_out.info)
    return fwd, raw_out


__all__ = (
    "compute_proj_itsss",
    "iterated_signal_space_separation",
    "apply_itsss_to_forward",
    "_compute_itsss_model",
    "_extract_itsss_components",
    "_itsss_dplm",
    "_itsss_slm",
    "_itsss_temporal_tsss",
    "_itsss_vslm",
    "_x_iterative",
)
