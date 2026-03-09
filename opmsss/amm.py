# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

from copy import deepcopy
from math import factorial, lgamma

import numpy as np
from scipy.linalg import orth, pinv, svd

import mne
from mne._fiff.constants import FIFF
from mne._fiff.pick import _picks_to_idx, pick_info
from mne._fiff.proj import Projection, make_projector
from mne.forward.forward import Forward
from mne.io import BaseRaw
from mne.transforms import Transform, apply_trans, invert_transform
from mne.utils import _check_option, _validate_type, logger, verbose, warn

_AMM_PROJ_PREFIX = "AMM:"
_AMM_SUPPORTED_COILS = (
    FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG,
    FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2,
    FIFF.FIFFV_COIL_FIELDLINE_OPM_MAG_GEN1,
    FIFF.FIFFV_COIL_KERNEL_OPM_MAG_GEN1,
)
_AMM_SUPPORTED_FRAMES = (FIFF.FIFFV_COORD_DEVICE, FIFF.FIFFV_COORD_HEAD)


def _safe_std(data, *, omit_nan=False):
    func = np.nanstd if omit_nan else np.std
    kwargs = dict(axis=0, ddof=1)
    std = func(data, **kwargs)
    std[~np.isfinite(std) | (std == 0)] = 1.0
    return std


def _standardize_columns(data, *, omit_nan=False):
    mean_func = np.nanmean if omit_nan else np.mean
    data = data - mean_func(data, axis=0, keepdims=True)
    return data / _safe_std(data, omit_nan=omit_nan)[np.newaxis, :]


def _resolve_opm_picks(info, picks, exclude, *, interpolate_bads):
    if interpolate_bads and exclude == "bads":
        exclude = []
    return _picks_to_idx(info, picks, none="meg", exclude=exclude, with_ref_meg=False)


def _good_mask_from_bads(info):
    bads = set(info["bads"])
    return np.array([name not in bads for name in info["ch_names"]], bool)


def _selector_from_mask(mask):
    mask = np.asarray(mask, bool)
    selector = np.zeros((int(np.sum(mask)), len(mask)), float)
    selector[np.arange(selector.shape[0]), np.where(mask)[0]] = 1.0
    return selector


def _log_reconstructed_meg_bads(info):
    recons = [ch for ch in info["bads"] if ch in info["ch_names"]]
    if recons:
        logger.info("    Bad MEG channels being reconstructed: %s", recons)
    else:
        logger.info("    No bad MEG channels")


def _reset_selected_meg_bads(info, ch_names):
    ch_names = set(ch_names)
    meg_picks = _picks_to_idx(info, "meg", none="meg", exclude=[], with_ref_meg=False)
    meg_names = {info["ch_names"][pick] for pick in meg_picks if info["ch_names"][pick] in ch_names}
    info["bads"] = [bad for bad in info["bads"] if bad not in meg_names]


def _fit_full_operator(basis, good_mask):
    good_mask = np.asarray(good_mask, bool)
    if not np.any(good_mask):
        raise ValueError("All picked MEG channels are marked bad; cannot fit harmonics.")
    selector = _selector_from_mask(good_mask)
    return basis @ pinv(basis[good_mask]) @ selector


def _orth_projector_basis(operator):
    residual = np.eye(operator.shape[0]) - operator
    basis = orth(residual.T)
    return basis.T


def _plm(x, degree, order):
    b = (-1) ** order * 2**degree
    pl = np.zeros_like(x, dtype=float)
    xsq = (1 - x**2) ** (order / 2)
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
        pl += b * xsq * coeff * x ** (k - order)
    return pl


def _dplm_dtheta(theta, degree, order):
    b = (-1) ** order * 2**degree
    dpl = np.zeros_like(theta, dtype=float)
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
        dpl += b * coeff * (
            order * np.cos(theta) ** (k - order + 1) * np.sin(theta) ** (order - 1)
            - (k - order)
            * np.sin(theta) ** (order + 1)
            * np.cos(theta) ** (k - order - 1)
        )
    return np.nan_to_num(dpl)


def _spm_slm(theta, phi, order):
    n_basis = order**2 + 2 * order
    slm = np.zeros((len(theta), n_basis), dtype=float)
    dphi = np.zeros_like(slm)
    dtheta = np.zeros_like(slm)
    count = 0
    x = np.cos(theta)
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
                leg = _plm(x, degree, abs_m)
                slm[:, count] = scale * leg * np.sin(abs_m * phi)
                dphi[:, count] = abs_m * scale * leg * np.cos(abs_m * phi)
                dtheta[:, count] = (
                    scale * _dplm_dtheta(theta, degree, abs_m) * np.sin(abs_m * phi)
                )
            elif m == 0:
                leg = _plm(x, degree, 0)
                scale0 = np.sqrt((2 * degree + 1) / (4 * np.pi))
                slm[:, count] = scale0 * leg
                dtheta[:, count] = scale0 * _dplm_dtheta(theta, degree, 0)
            else:
                leg = _plm(x, degree, m)
                slm[:, count] = scale * leg * np.cos(m * phi)
                dphi[:, count] = -m * scale * leg * np.sin(m * phi)
                dtheta[:, count] = scale * _dplm_dtheta(theta, degree, m) * np.cos(
                    m * phi
                )
            count += 1
    return slm, dphi, dtheta


def _plmhat(major, a, c, degree, order):
    c = c + 1e-16
    order = abs(order)
    lg = lgamma(2 * degree + 1) - lgamma(1) - lgamma(degree + 1) - lgamma(
        degree - order + 1
    )
    num = np.full_like(major, lg, dtype=float)
    denom = np.full_like(major, lg, dtype=float)
    for k in range(1, degree // 2 + 1):
        if degree - 2 * k - order + 1 > 0:
            lg = (
                lgamma(2 * degree - 2 * k + 1)
                - lgamma(k + 1)
                - lgamma(degree - k + 1)
                - lgamma(degree - 2 * k - order + 1)
            )
            num = num + np.log1p(
                ((-1) ** k) * np.exp(lg + 2 * k * np.log(c / major) - num)
            )
            denom = denom + np.log1p(
                ((-1) ** k) * np.exp(lg + 2 * k * np.log(c / a) - denom)
            )
    series = num - denom
    lt1t2 = (degree - order) * np.log(major / a) + order / 2 * np.log(
        (major**2 - c**2) / (a**2 - c**2)
    )
    return np.exp(lt1t2 + series)


def _dplmhatdmajor(major, a, c, degree, order):
    c = c + 1e-16
    order = abs(order)
    lt1t2 = (degree - order) * np.log(major / a) + order / 2 * np.log(
        (major**2 - c**2) / (a**2 - c**2)
    )
    u = np.exp(lt1t2)
    minor = np.sqrt(major**2 - c**2)
    minor_ref = np.sqrt(a**2 - c**2)
    dudr = np.zeros_like(major, dtype=float)
    if degree - order > 0:
        dudr1 = (
            np.log(degree - order)
            + (degree - order - 1) * np.log(major)
            + order * np.log(minor)
            - (degree - order) * np.log(a)
            - order * np.log(minor_ref)
        )
        dudr += np.nan_to_num(np.exp(dudr1))
    if order > 0:
        dudr2 = (
            np.log(order)
            + (degree - order + 1) * np.log(major)
            + (order - 2) * np.log(minor)
            - (degree - order) * np.log(a)
            - order * np.log(minor_ref)
        )
        dudr += np.nan_to_num(np.exp(dudr2))
    lg = lgamma(2 * degree + 1) - lgamma(1) - lgamma(degree + 1) - lgamma(
        degree - order + 1
    )
    num = np.full_like(major, lg, dtype=float)
    denom = np.full_like(major, lg, dtype=float)
    num2 = np.zeros_like(major, dtype=float)
    for k in range(1, degree // 2 + 1):
        if degree - 2 * k - order + 1 > 0:
            lg = (
                lgamma(2 * degree - 2 * k + 1)
                - lgamma(k + 1)
                - lgamma(degree - k + 1)
                - lgamma(degree - 2 * k - order + 1)
            )
            num = num + np.log1p(
                ((-1) ** k) * np.exp(lg + 2 * k * np.log(c / major) - num)
            )
            denom = denom + np.log1p(
                ((-1) ** k) * np.exp(lg + 2 * k * np.log(c / a) - denom)
            )
            num2 += ((-1) ** k) * np.exp(lg) * (-2 * k) * (c / major) ** (2 * k) / major
    v = np.exp(num - denom)
    dvdr = num2 / np.exp(denom)
    return v * dudr + u * dvdr


def _plhat(major, a, c, order):
    cols = []
    for degree in range(1, order + 1):
        for m in range(-degree, degree + 1):
            cols.append(_plmhat(major, a, c, degree, m))
    return np.column_stack(cols)


def _dplhatdmajor(major, a, c, order):
    cols = []
    for degree in range(1, order + 1):
        for m in range(-degree, degree + 1):
            cols.append(_dplmhatdmajor(major, a, c, degree, m))
    return np.column_stack(cols)


def _qlmhat(major, a, c, degree, order):
    order = abs(order)
    if c == 0:
        lt1t2 = (-degree - order - 1) * np.log(major / a) + order / 2 * np.log(
            (major**2 - c**2) / (a**2 - c**2)
        )
        return np.exp(lt1t2)
    k = 0
    lg = (
        lgamma((1 + degree + order) / 2 + k)
        + lgamma((2 + degree + order) / 2 + k)
        - lgamma(degree + 3 / 2 + k)
    )
    f1_term = np.exp(lg + 2 * k * np.log(c / major))
    f2_term = np.full_like(major, np.exp(lg + 2 * k * np.log(c / a)), dtype=float)
    f1 = f1_term.copy()
    f2 = f2_term.copy()
    check = np.vstack([f1_term, f2_term])
    while np.any(check > 1e-32) and k < 5000:
        k += 1
        lg = (
            lgamma((1 + degree + order) / 2 + k)
            + lgamma((2 + degree + order) / 2 + k)
            - lgamma(degree + 3 / 2 + k)
            - np.sum(np.log(np.arange(1, k + 1)))
        )
        f1_term = np.exp(lg + 2 * k * np.log(c / major))
        f2_term = np.full_like(major, np.exp(lg + 2 * k * np.log(c / a)), dtype=float)
        f1 += f1_term
        f2 += f2_term
        check = np.vstack([f1_term, f2_term])
    lt1t2 = (-degree - order - 1) * np.log(major / a) + order / 2 * np.log(
        (major**2 - c**2) / (a**2 - c**2)
    )
    return np.exp(lt1t2 + np.log(f1) - np.log(f2))


def _dqlmhatdmajor(major, a, c, degree, order, *, mode):
    order = abs(order)
    c = c + 1e-32
    k = 0
    lg = (
        lgamma((1 + degree + order) / 2 + k)
        + lgamma((2 + degree + order) / 2 + k)
        - lgamma(degree + 3 / 2 + k)
    )
    f1_term = np.exp(lg + 2 * k * np.log(c / major))
    f2_term = np.full_like(major, np.exp(lg + 2 * k * np.log(c / a)), dtype=float)
    f1 = f1_term.copy()
    f2 = f2_term.copy()
    check = np.vstack([f1_term, f2_term])
    while np.any(check > 1e-16) and k < 5000:
        k += 1
        lg = (
            lgamma((1 + degree + order) / 2 + k)
            + lgamma((2 + degree + order) / 2 + k)
            - lgamma(degree + 3 / 2 + k)
            - np.sum(np.log(np.arange(1, k + 1)))
        )
        f1_term = np.exp(lg + 2 * k * np.log(c / major))
        f2_term = np.full_like(major, np.exp(lg + 2 * k * np.log(c / a)), dtype=float)
        f1 += f1_term
        f2 += f2_term
        check = np.vstack([f1_term, f2_term])
    lt1t2 = (-degree - order - 1) * np.log(major / a) + order / 2 * np.log(
        (major**2 - c**2) / (a**2 - c**2)
    )
    u = np.exp(lt1t2)
    v = f1 / f2
    if mode == "matlab":
        # Match spm_ipharm.m exactly: dvdmajortmp is initialized from the
        # k=0 term, which is identically zero, so the while-loop never runs.
        dvdmajor = np.zeros_like(major, dtype=float)
    else:
        dvdmajor = np.zeros_like(major, dtype=float)
        for k in range(1, 5001):
            lg = (
                lgamma((1 + degree + order) / 2 + k)
                + lgamma((2 + degree + order) / 2 + k)
                - lgamma(degree + 3 / 2 + k)
                - np.sum(np.log(np.arange(1, k + 1)))
            )
            term = (-2 * k / major) * np.exp(lg + 2 * k * np.log(c / major))
            dvdmajor += term
            if not np.any(np.abs(term) > 1e-32):
                break
        dvdmajor /= f2
    minor = np.sqrt(major**2 - c**2)
    lt1 = (
        (-degree - order - 2) * np.log(major)
        + order * np.log(minor)
        - (-degree - order - 1) * np.log(a)
        - order / 2 * np.log(a**2 - c**2)
    )
    dudmajor = (-degree - order - 1) * np.exp(lt1)
    if order > 0:
        lt2 = (
            np.log(order)
            + (-degree - order) * np.log(major)
            + (order - 2) * np.log(minor)
            - (-degree - order - 1) * np.log(a)
            - order / 2 * np.log(a**2 - c**2)
        )
        dudmajor += np.nan_to_num(np.exp(lt2))
    return u * dvdmajor + v * dudmajor


def _qlhat(major, a, c, order):
    cols = []
    for degree in range(1, order + 1):
        for m in range(-degree, degree + 1):
            cols.append(_qlmhat(major, a, c, degree, m))
    return np.column_stack(cols)


def _dqlhatdmajor(major, a, c, order, *, mode):
    cols = []
    for degree in range(1, order + 1):
        for m in range(-degree, degree + 1):
            cols.append(_dqlmhatdmajor(major, a, c, degree, m, mode=mode))
    return np.column_stack(cols)


def _prolate_geometry(v, n, a, b):
    c = float(np.sqrt(max(a**2 - b**2, 0.0)))
    t = np.sum(v**2, axis=1) + c**2
    major = np.sqrt(t + np.sqrt(t**2 - 4 * v[:, 1] ** 2 * c**2)) / np.sqrt(2)
    phi = np.arctan2(v[:, 2], v[:, 0])
    tmp = np.clip(v[:, 1] / major, -1.0, 1.0)
    nabla = np.arccos(tmp)
    denom = np.sqrt(major**2 - c**2 * np.cos(nabla) ** 2)
    emajor = (
        major * np.sin(nabla) * np.cos(phi) * n[:, 0]
        + major * np.sin(nabla) * np.sin(phi) * n[:, 2]
        + np.sqrt(major**2 - c**2) * np.cos(nabla) * n[:, 1]
    ) / denom
    enabla = (
        np.sqrt(major**2 - c**2) * np.cos(nabla) * np.cos(phi) * n[:, 0]
        + np.sqrt(major**2 - c**2) * np.cos(nabla) * np.sin(phi) * n[:, 2]
        - major * np.sin(nabla) * n[:, 1]
    ) / denom
    ephi = np.cos(phi) * n[:, 2] - np.sin(phi) * n[:, 0]
    hmajor = np.sqrt((major**2 - c**2 * np.cos(nabla) ** 2) / (major**2 - c**2))
    hnabla = np.sqrt(major**2 - c**2 * np.cos(nabla) ** 2)
    hphi = np.sqrt(major**2 - c**2) * np.sin(nabla)
    return major, phi, nabla, c, emajor, enabla, ephi, hmajor, hnabla, hphi


def _spm_epharm(v, n, a, b, order):
    (
        major,
        phi,
        nabla,
        c,
        emajor,
        enabla,
        ephi,
        hmajor,
        hnabla,
        hphi,
    ) = _prolate_geometry(v, n, a, b)
    slm, dslmdphi, dslmdnabla = _spm_slm(nabla, phi, order)
    pl = _plhat(major, a, c, order)
    dpl = _dplhatdmajor(major, a, c, order)
    dpslmdphi = pl * dslmdphi
    dpslmdnabla = pl * dslmdnabla
    dpslmdmajor = dpl * slm
    gphi = (ephi / hphi)[:, np.newaxis] * dpslmdphi
    gphi[hphi == 0] = 0.0
    gnabla = (enabla / hnabla)[:, np.newaxis] * dpslmdnabla
    gmajor = (emajor / hmajor)[:, np.newaxis] * dpslmdmajor
    return _standardize_columns(gmajor + gphi + gnabla)


def _spm_ipharm(v, n, a, b, order, *, mode):
    (
        major,
        phi,
        nabla,
        c,
        emajor,
        enabla,
        ephi,
        hmajor,
        hnabla,
        hphi,
    ) = _prolate_geometry(v, n, a, b)
    slm, dslmdphi, dslmdnabla = _spm_slm(nabla, phi, order)
    ql = _qlhat(major, a, c, order)
    dql = _dqlhatdmajor(major, a, c, order, mode=mode)
    dpslmdphi = ql * dslmdphi
    dpslmdnabla = ql * dslmdnabla
    dpslmdmajor = dql * slm
    gphi = (ephi / hphi)[:, np.newaxis] * dpslmdphi
    gphi[hphi == 0] = 0.0
    gnabla = (enabla / hnabla)[:, np.newaxis] * dpslmdnabla
    gmajor = (emajor / hmajor)[:, np.newaxis] * dpslmdmajor
    return _standardize_columns(gmajor + gphi + gnabla, omit_nan=True)


def _spheroid_fit(xyz, axis):
    x, y, z = xyz.T
    ones = np.ones(len(x))
    b = x**2 + y**2 + z**2
    if axis == 1:
        a = np.column_stack([y**2 + z**2 - 2 * x**2, 2 * x, 2 * y, 2 * z, ones])
        beta = pinv(a) @ b
        vals = np.array(
            [-2 * beta[0] - 1, beta[0] - 1, beta[0] - 1, 0, 0, 0, *beta[1:]]
        )
    elif axis == 2:
        a = np.column_stack([x**2 + z**2 - 2 * y**2, 2 * x, 2 * y, 2 * z, ones])
        beta = pinv(a) @ b
        vals = np.array(
            [beta[0] - 1, -2 * beta[0] - 1, beta[0] - 1, 0, 0, 0, *beta[1:]]
        )
    else:
        a = np.column_stack([x**2 + y**2 - 2 * z**2, 2 * x, 2 * y, 2 * z, ones])
        beta = pinv(a) @ b
        vals = np.array(
            [beta[0] - 1, beta[0] - 1, -2 * beta[0] - 1, 0, 0, 0, *beta[1:]]
        )
    mat = np.array(
        [
            [vals[0], vals[3], vals[4], vals[6]],
            [vals[3], vals[1], vals[5], vals[7]],
            [vals[4], vals[5], vals[2], vals[8]],
            [vals[6], vals[7], vals[8], vals[9]],
        ]
    )
    origin = -np.linalg.solve(mat[:3, :3], vals[6:9])
    trans = np.eye(4)
    trans[3, :3] = origin
    rot = trans @ mat @ trans.T
    eigvals, eigvecs = np.linalg.eig(rot[:3, :3] / -rot[3, 3])
    radii = np.sqrt(1 / np.abs(eigvals))
    radii *= np.sign(eigvals)
    radii = eigvecs @ radii
    return np.real_if_close(origin), np.real_if_close(radii)


def _fit_amm_spheroid(pos, ori):
    v = pos.copy()
    n = ori.copy()
    fits = []
    is_prolate = []
    for axis in (1, 2, 3):
        origin, radii = _spheroid_fit(v, axis)
        fits_axis = (
            (v[:, 0] - origin[0]) ** 2 / radii[0] ** 2
            + (v[:, 1] - origin[1]) ** 2 / radii[1] ** 2
            + (v[:, 2] - origin[2]) ** 2 / radii[2] ** 2
        )
        fits.append(np.std(fits_axis))
        if axis == 1:
            is_prolate.append(radii[0] > radii[1])
        elif axis == 2:
            is_prolate.append(radii[1] > radii[0])
        else:
            is_prolate.append(radii[2] > radii[1])
    if not any(is_prolate):
        raise ValueError("Array is not easily modelled as a prolate spheroid.")
    axis = np.where(is_prolate)[0][np.argmin(np.array(fits)[is_prolate])] + 1
    if axis == 1:
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        v = v @ rot.T
        n = n @ rot.T
        warn("2nd axis should be longest axis, please confirm spheroid fit")
    elif axis == 3:
        rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        v = v @ rot.T
        n = n @ rot.T
        warn("2nd axis should be longest axis, please confirm spheroid fit")
    origin, radii = _spheroid_fit(v, 2)
    radii = np.abs(np.real_if_close(radii))
    inside = (
        (v[:, 0] - origin[0]) ** 2 / radii[0] ** 2
        + (v[:, 1] - origin[1]) ** 2 / radii[1] ** 2
        + (v[:, 2] - origin[2]) ** 2 / radii[2] ** 2
    )
    count = int(np.sum(inside > 1))
    step = np.max(radii * 0.005)
    while count != len(v):
        trial = radii - step
        inside = (
            (v[:, 0] - origin[0]) ** 2 / trial[0] ** 2
            + (v[:, 1] - origin[1]) ** 2 / trial[1] ** 2
            + (v[:, 2] - origin[2]) ** 2 / trial[2] ** 2
        )
        new_count = int(np.sum(inside > 1))
        if new_count >= count:
            radii = trial
            count = new_count
        else:
            break
    return dict(position=v, orientation=n, origin=origin, radii=radii)


def _normalize_origin_frame(origin_frame):
    if origin_frame == "device":
        origin_frame = "meg"
    _check_option("origin_frame", origin_frame, ("meg", "head"))
    return origin_frame


def _get_origin_trans(info, coord_frame):
    coord_frame = _normalize_origin_frame(coord_frame)
    if coord_frame == "meg":
        return Transform("meg", "meg")
    if info["dev_head_t"] is None:
        return Transform("meg", "head")
    return info["dev_head_t"]


def _fit_centered_spheroid(pos, axis):
    shifted = np.asarray(pos, float)
    radius_sq = np.sum(shifted**2, axis=1)
    major_idx = axis - 1
    mat = np.column_stack([radius_sq, shifted[:, major_idx] ** 2])
    coeff, _, _, _ = np.linalg.lstsq(mat, np.ones(len(shifted)), rcond=None)
    minor_inv_sq, delta = coeff
    major_inv_sq = minor_inv_sq + delta
    if minor_inv_sq <= 0 or major_inv_sq <= 0:
        return None
    radii = np.full(3, 1.0 / np.sqrt(minor_inv_sq), float)
    radii[major_idx] = 1.0 / np.sqrt(major_inv_sq)
    fit = np.sum(shifted**2 / radii[np.newaxis, :] ** 2, axis=1)
    return radii, fit


def _fit_amm_spheroid_with_origin(pos, ori, origin):
    v = pos.copy() - np.asarray(origin, float)[np.newaxis, :]
    n = ori.copy()
    fits = []
    is_prolate = []
    radii_opts = []
    for axis in (1, 2, 3):
        result = _fit_centered_spheroid(v, axis)
        if result is None:
            fits.append(np.inf)
            is_prolate.append(False)
            radii_opts.append(None)
            continue
        radii, fits_axis = result
        fits.append(np.std(fits_axis))
        if axis == 1:
            is_prolate.append(radii[0] > radii[1])
        elif axis == 2:
            is_prolate.append(radii[1] > radii[0])
        else:
            is_prolate.append(radii[2] > radii[1])
        radii_opts.append(radii)
    if not any(is_prolate):
        raise ValueError("Array is not easily modelled as a prolate spheroid.")
    axis = np.where(is_prolate)[0][np.argmin(np.array(fits)[is_prolate])] + 1
    if axis == 1:
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        v = v @ rot.T
        n = n @ rot.T
        warn("2nd axis should be longest axis, please confirm spheroid fit")
    elif axis == 3:
        rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        v = v @ rot.T
        n = n @ rot.T
        warn("2nd axis should be longest axis, please confirm spheroid fit")
    radii, _ = _fit_centered_spheroid(v, 2)
    radii = np.abs(np.real_if_close(radii))
    inside = np.sum(v**2 / radii[np.newaxis, :] ** 2, axis=1)
    count = int(np.sum(inside > 1))
    step = np.max(radii * 0.005)
    while count != len(v):
        trial = radii - step
        inside = np.sum(v**2 / trial[np.newaxis, :] ** 2, axis=1)
        new_count = int(np.sum(inside > 1))
        if new_count >= count:
            radii = trial
            count = new_count
        else:
            break
    return dict(position=v, orientation=n, origin=np.zeros(3), radii=radii)


def _get_amm_sensor_geometry(info, *, coord_frame="meg"):
    coord_frame = _normalize_origin_frame(coord_frame)
    target_frame = FIFF.FIFFV_COORD_DEVICE if coord_frame == "meg" else FIFF.FIFFV_COORD_HEAD
    dev_head_t = _get_origin_trans(info, "head")
    head_dev_t = invert_transform(dev_head_t)
    pos = []
    ori = []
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
        if not np.isfinite(ch["loc"][:3]).all() or not np.isfinite(ch["loc"][-3:]).all():
            bad_locs.append(ch["ch_name"])
            continue
        this_ori = ch["loc"][-3:].astype(float)
        norm = np.linalg.norm(this_ori)
        if norm == 0:
            bad_locs.append(ch["ch_name"])
            continue
        this_pos = ch["loc"][:3].astype(float)
        if ch["coord_frame"] != target_frame:
            if (
                ch["coord_frame"] == FIFF.FIFFV_COORD_DEVICE
                and target_frame == FIFF.FIFFV_COORD_HEAD
            ):
                use_trans = dev_head_t
            elif (
                ch["coord_frame"] == FIFF.FIFFV_COORD_HEAD
                and target_frame == FIFF.FIFFV_COORD_DEVICE
            ):
                use_trans = head_dev_t
            else:
                bad_frames.append(ch["ch_name"])
                continue
            this_pos = apply_trans(use_trans, this_pos)
            this_ori = apply_trans(use_trans, this_ori, move=False)
        pos.append(this_pos)
        ori.append(this_ori / np.linalg.norm(this_ori))
    if bad_coils:
        raise ValueError(
            "AMM currently supports OPM channels with point-like magnetometer "
            f"geometry only. Unsupported channels: {bad_coils}"
        )
    if bad_frames:
        raise ValueError(
            "AMM requires MEG channels in device or head coordinates. Bad channels: "
            f"{bad_frames}"
        )
    if bad_locs:
        raise ValueError(
            "AMM requires finite sensor positions and orientations. Bad channels: "
            f"{bad_locs}"
        )
    return np.array(pos, float), np.array(ori, float)


def _reduce_internal_basis(internal, reducerank):
    if reducerank in (None, 0):
        return internal
    u, s, _ = svd(internal, full_matrices=False)
    if isinstance(reducerank, int):
        keep = reducerank
    else:
        reducerank = float(reducerank)
        keep = int(np.sum(np.cumsum(s) / np.sum(s) < reducerank))
        keep = max(keep, 1)
    return u[:, :keep]


def _rank_and_cond(singular_values, tol):
    if singular_values.size == 0:
        return 0, np.inf
    rank = int(np.sum(singular_values > tol))
    if rank == 0:
        return 0, np.inf
    cond = float(singular_values[0] / singular_values[rank - 1])
    return rank, cond


def _check_origin(origin):
    if isinstance(origin, str):
        _check_option("origin", origin, ("auto",))
        return origin
    origin = np.asarray(origin, float)
    if origin.shape != (3,):
        raise ValueError(f"origin must be 'auto' or shape (3,), got shape {origin.shape}")
    return origin


def _compute_amm_model(
    info,
    *,
    int_order,
    ext_order,
    reducerank=None,
    mode="paper",
    origin="auto",
    origin_frame="meg",
    interpolate_bads=False,
):
    _check_option("mode", mode, ("paper", "matlab"))
    origin = _check_origin(origin)
    origin_frame = _normalize_origin_frame(origin_frame)
    fit_frame = "meg" if isinstance(origin, str) else origin_frame
    pos, ori = _get_amm_sensor_geometry(info, coord_frame=fit_frame)
    good_mask = _good_mask_from_bads(info)
    if interpolate_bads and not np.any(good_mask):
        raise ValueError("All picked MEG channels are marked bad; cannot fit harmonics.")
    if isinstance(origin, str):
        spheroid = _fit_amm_spheroid(pos, ori)
        fit_origin = spheroid["origin"]
        fit_mode = "auto"
    else:
        spheroid = _fit_amm_spheroid_with_origin(pos, ori, origin)
        fit_origin = origin
        fit_mode = "fixed"
    v = spheroid["position"] - spheroid["origin"][np.newaxis, :]
    n = spheroid["orientation"]
    a = float(np.max(spheroid["radii"]))
    b = float(np.min(spheroid["radii"]))
    external = _spm_epharm(v, n, a, b, ext_order)
    internal = _spm_ipharm(v, n, a, b, int_order, mode=mode)
    internal = _reduce_internal_basis(internal, reducerank)
    n_fit = int(np.sum(good_mask)) if interpolate_bads else info["nchan"]
    n_dims = external.shape[1] + internal.shape[1]
    if n_dims > n_fit:
        raise ValueError(
            "Not enough good channel dimensions for requested int_order/ext_order: "
            f"{n_dims} basis vectors for {n_fit} fitting channels."
        )
    u_ext, s_ext, _ = svd(external, full_matrices=False)
    tol_ext = np.finfo(float).eps * max(external.shape) * (s_ext[0] if s_ext.size else 1.0)
    rank_ext = int(np.sum(s_ext > tol_ext))
    ext_basis = u_ext[:, :rank_ext]
    pout = ext_basis @ ext_basis.T
    rout = np.eye(len(info["ch_names"])) - pout
    amm_matrix = rout @ internal
    u_amm, s_amm, _ = svd(amm_matrix, full_matrices=False)
    tol_amm = np.finfo(float).eps * max(amm_matrix.shape) * (s_amm[0] if s_amm.size else 1.0)
    rank_amm, cond_amm = _rank_and_cond(s_amm, tol_amm)
    logger.info("AMM selected %d channels", len(info["ch_names"]))
    logger.info("AMM design rank: %d", rank_amm)
    logger.info("AMM design condition number: %.6g", cond_amm)
    keep_basis = u_amm[:, :rank_amm]
    projector = keep_basis @ keep_basis.T
    projector = 0.5 * (projector + projector.T)
    if interpolate_bads:
        _log_reconstructed_meg_bads(info)
        operator = _fit_full_operator(keep_basis, good_mask)
        external_operator = _fit_full_operator(ext_basis, good_mask)
    else:
        operator = projector
        external_operator = pout
    reject_basis = _orth_projector_basis(operator)
    return dict(
        external=external,
        internal=internal,
        projector=projector,
        external_projector=external_operator,
        exact_operator=operator,
        rejected_basis=reject_basis,
        rank=rank_amm,
        condition=cond_amm,
        spheroid=spheroid,
        fit_origin=fit_origin,
        fit_frame=fit_frame,
        fit_mode=fit_mode,
        a=a,
        b=b,
        good_mask=good_mask,
        interpolate_bads=bool(interpolate_bads),
    )


def _make_amm_projection(
    info,
    *,
    int_order,
    ext_order,
    reducerank=None,
    mode="paper",
    origin="auto",
    origin_frame="meg",
    interpolate_bads=False,
):
    model = _compute_amm_model(
        info,
        int_order=int_order,
        ext_order=ext_order,
        reducerank=reducerank,
        mode=mode,
        origin=origin,
        origin_frame=origin_frame,
        interpolate_bads=interpolate_bads,
    )
    data = model["rejected_basis"]
    proj_data = dict(
        col_names=info["ch_names"],
        row_names=None,
        data=data,
        ncol=info["nchan"],
        nrow=data.shape[0],
    )
    if model["interpolate_bads"]:
        proj_data["amm_operator"] = model["exact_operator"].copy()
    proj = Projection(
        active=False,
        data=proj_data,
        desc=(
            f"{_AMM_PROJ_PREFIX} int={int_order} ext={ext_order} mode={mode} "
            f"origin={model['fit_mode']} frame={model['fit_frame']}"
        ),
    )
    return proj, model


def _get_active_projector(info):
    projs = [deepcopy(proj) for proj in info["projs"] if proj["active"]]
    if not projs:
        return None
    return make_projector(projs, info["ch_names"], bads=info["bads"], include_active=True)[0]


def _get_active_projector_excluding(info, prefix):
    projs = [
        deepcopy(proj)
        for proj in info["projs"]
        if proj["active"] and not proj["desc"].startswith(prefix)
    ]
    if not projs:
        return None
    info_like = dict(ch_names=info["ch_names"], bads=info["bads"], projs=projs)
    return _get_active_projector(info_like)


def _get_amm_proj(info):
    projs = [proj for proj in info["projs"] if proj["desc"].startswith(_AMM_PROJ_PREFIX)]
    if len(projs) != 1:
        raise ValueError(
            "Expected exactly one AMM projector in info['projs'], "
            f"found {len(projs)}."
        )
    return deepcopy(projs[0])


def _check_no_existing_method_proj(info, prefix, name):
    count = sum(proj["desc"].startswith(prefix) for proj in info["projs"])
    if count:
        raise ValueError(
            f"raw.info['projs'] already contains {count} {name} projector(s). "
            f"{name} can only be applied once to a raw object."
        )


def _require_active_method_proj(proj, name):
    if not proj["active"]:
        raise ValueError(
            f"The stored {name} projector is inactive. Run the corresponding "
            f"denoising function before applying {name} to a forward model."
        )


def _get_amm_operator(proj, ch_names=None):
    operator = proj["data"].get("amm_operator")
    if operator is None:
        return None
    operator = np.array(operator, float)
    proj_names = proj["data"]["col_names"]
    if operator.shape != (len(proj_names), len(proj_names)):
        raise ValueError("Stored AMM operator shape does not match projector channel names.")
    if ch_names is None or list(ch_names) == proj_names:
        return operator
    name_to_idx = {name: idx for idx, name in enumerate(proj_names)}
    try:
        order = [name_to_idx[name] for name in ch_names]
    except KeyError as exc:
        raise ValueError(f"Channel {exc.args[0]!r} missing from stored AMM operator.") from exc
    return operator[np.ix_(order, order)]


def _run_temporal_cca(data, projector, external_projector, *, corr_limit, window_samp):
    if corr_limit >= 1.0:
        return data, 0
    chunks = list(range(0, data.shape[1], window_samp))
    if chunks[-1] != data.shape[1]:
        chunks.append(data.shape[1])
    removed = 0
    out = data.copy()
    for start, stop in zip(chunks[:-1], chunks[1:]):
        block = out[:, start:stop]
        inner = projector @ block
        outer = external_projector @ block
        inter = block - inner - outer
        o_inner = orth(inner.T)
        o_inter = orth(inter.T)
        if o_inner.size == 0 or o_inter.size == 0:
            continue
        _, s, vh = svd(o_inner.T @ o_inter, full_matrices=False)
        mask = s > corr_limit
        if not np.any(mask):
            continue
        noise_vec = o_inter @ vh.T[:, mask]
        model = noise_vec @ (noise_vec.T @ inner.T)
        out[:, start:stop] = inner - model.T
        removed += int(np.sum(mask))
    return out, removed


@verbose
def compute_proj_amm(
    info,
    int_order=9,
    ext_order=2,
    picks="meg",
    exclude="bads",
    *,
    reducerank=None,
    mode="paper",
    origin="auto",
    origin_frame="meg",
    interpolate_bads=False,
    verbose=None,
):
    """Generate an AMM projector for OPM MEG data.

    Parameters
    ----------
    info : instance of Info
        Measurement info.
    int_order : int
        Internal harmonic order.
    ext_order : int
        External harmonic order.
    picks : str | array-like | slice | None
        Channels to include.
    exclude : list | 'bads'
        Channels to exclude when using type-based picks.
    reducerank : int | float | None
        Optional internal-basis rank reduction.
    mode : {'paper', 'matlab'}
        Whether to use the intended paper equations or MATLAB compatibility
        behavior where the reference implementation diverges.
    origin : array-like, shape (3,) | 'auto'
        Spheroid origin. The default ``'auto'`` preserves the original AMM
        behavior by fitting the origin from the selected sensors.
    origin_frame : {'meg', 'device', 'head'}
        Coordinate frame for `origin` when a numeric origin is supplied.
        ``'meg'``/``'device'`` uses device coordinates.
    """
    picks = _resolve_opm_picks(
        info, picks, exclude, interpolate_bads=interpolate_bads
    )
    info = pick_info(info, picks)
    proj, _ = _make_amm_projection(
        info,
        int_order=int_order,
        ext_order=ext_order,
        reducerank=reducerank,
        mode=mode,
        origin=origin,
        origin_frame=origin_frame,
        interpolate_bads=interpolate_bads,
    )
    return [proj]


@verbose
def adaptive_multipole_model(
    raw,
    int_order=9,
    ext_order=2,
    corr_limit=1.0,
    window=10.0,
    picks="meg",
    exclude="bads",
    *,
    reducerank=None,
    mode="paper",
    origin="auto",
    origin_frame="meg",
    interpolate_bads=False,
    copy=True,
    verbose=None,
):
    """Apply the AMM projector to OPM MEG data.

    The explicit default ``origin='auto', origin_frame='meg'`` preserves the
    original behavior of fitting the spheroid origin from the selected sensors
    in device coordinates. Supplying a numeric origin instead uses the given
    device or head coordinate frame. When ``interpolate_bads=True``, the AMM
    model is fit on good picked MEG channels, reconstructs picked MEG channels
    marked bad, and clears only those reconstructed MEG channels from
    ``raw.info['bads']``. AMM can only be applied once to a raw object.
    """
    _validate_type(raw, BaseRaw, "raw")
    raw_amm = raw.copy() if copy else raw
    raw_amm.load_data()
    _check_no_existing_method_proj(raw_amm.info, _AMM_PROJ_PREFIX, "AMM")
    picks = _resolve_opm_picks(
        raw_amm.info,
        picks,
        exclude,
        interpolate_bads=interpolate_bads,
    )
    info = pick_info(raw_amm.info, picks)
    proj, model = _make_amm_projection(
        info,
        int_order=int_order,
        ext_order=ext_order,
        reducerank=reducerank,
        mode=mode,
        origin=origin,
        origin_frame=origin_frame,
        interpolate_bads=interpolate_bads,
    )
    picked = raw_amm.get_data(picks=picks)
    projected = model["exact_operator"] @ picked
    if corr_limit < 1.0:
        window_samp = max(int(round(window * raw_amm.info["sfreq"])), 1)
        projected, removed = _run_temporal_cca(
            picked,
            model["exact_operator"],
            model["external_projector"],
            corr_limit=corr_limit,
            window_samp=window_samp,
        )
        logger.info("AMM temporal CCA removed %d canonical components", removed)
    else:
        logger.info("AMM temporal CCA disabled")
    raw_amm._data[picks] = projected
    proj["active"] = True
    with raw_amm.info._unlock():
        raw_amm.info["projs"].append(proj)
        if interpolate_bads:
            _reset_selected_meg_bads(raw_amm.info, info["ch_names"])
    if interpolate_bads:
        raw_amm._projector = _get_active_projector_excluding(raw_amm.info, _AMM_PROJ_PREFIX)
    else:
        raw_amm._projector = _get_active_projector(raw_amm.info)
    return raw_amm


@verbose
def apply_amm_to_forward(forward, raw, *, copy=True, verbose=None):
    """Apply the stored active AMM operator to a forward model."""
    _validate_type(forward, Forward, "forward")
    _validate_type(raw, BaseRaw, "raw")
    fwd = forward.copy() if copy else forward
    raw_out = raw.copy() if copy else raw
    amm_proj = _get_amm_proj(raw_out.info)
    _require_active_method_proj(amm_proj, "AMM")
    proj_op = _get_amm_operator(amm_proj, fwd["sol"]["row_names"])
    if proj_op is None:
        proj_op, _, _ = make_projector(
            [amm_proj],
            fwd["sol"]["row_names"],
            bads=fwd["info"]["bads"],
            include_active=True,
        )
    fwd["sol"]["data"] = proj_op @ fwd["sol"]["data"]
    fwd["_orig_sol"] = proj_op @ fwd["_orig_sol"]
    if fwd["sol_grad"] is not None:
        fwd["sol_grad"]["data"] = proj_op @ fwd["sol_grad"]["data"]
        fwd["_orig_sol_grad"] = proj_op @ fwd["_orig_sol_grad"]
    with raw_out.info._unlock():
        raw_out.info["projs"] = [
            proj
            for proj in raw_out.info["projs"]
            if not proj["desc"].startswith(_AMM_PROJ_PREFIX)
        ]
    raw_out._projector = _get_active_projector(raw_out.info)
    return fwd, raw_out


__all__ = (
    "adaptive_multipole_model",
    "apply_amm_to_forward",
    "compute_proj_amm",
    "_compute_amm_model",
    "_fit_amm_spheroid",
    "_spm_epharm",
    "_spm_ipharm",
    "_spm_slm",
)
