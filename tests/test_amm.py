# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import mne
from mne._fiff.constants import FIFF
from mne._fiff.pick import pick_info
from mne._fiff.proj import make_projector
from mne.forward.forward import Forward
from mne.io import RawArray, read_raw_fif
from mne.transforms import Transform, apply_trans
from mne.utils import catch_logging
from opmsss import adaptive_multipole_model, apply_amm_to_forward, compute_proj_amm
from opmsss.amm import (
    _compute_amm_model,
    _fit_amm_spheroid,
    _get_amm_operator,
    _get_amm_sensor_geometry,
    _spm_epharm,
    _spm_ipharm,
    _spm_slm,
)

root = Path(__file__).resolve().parents[1]
opm_fname = root / "data" / "opm-noise_meg.fif"
opm_bads_fname = root / "data" / "opm-noise-bads_meg.fif"
spm_dir = root / "spm"
amm_dir = root / "docs" / "amm"


@pytest.fixture(scope="module")
def opm_raw():
    raw = read_raw_fif(opm_fname, preload=False)
    meg_names = [raw.ch_names[p] for p in mne.pick_types(raw.info, meg=True, exclude=[])]
    stim_names = [raw.ch_names[p] for p in mne.pick_types(raw.info, stim=True, exclude=[])]
    raw.pick(meg_names + stim_names[:1]).crop(0, 1).load_data()
    return raw


@pytest.fixture(scope="module")
def opm_bad_raw():
    raw = read_raw_fif(opm_bads_fname, preload=False)
    meg_names = [raw.ch_names[p] for p in mne.pick_types(raw.info, meg=True, exclude=[])]
    stim_names = [raw.ch_names[p] for p in mne.pick_types(raw.info, stim=True, exclude=[])]
    raw.pick(meg_names + stim_names[:1]).crop(0, 1).load_data()
    return raw


@pytest.fixture(scope="module")
def matlab_env():
    try:
        import matlab
        import matlab.engine
    except Exception as exc:
        pytest.skip(f"matlab.engine unavailable: {exc}")
    try:
        eng = matlab.engine.connect_matlab("MATLAB_893")
    except Exception as exc:
        pytest.skip(f"MATLAB_893 unavailable: {exc}")
    eng.addpath(str(spm_dir), nargout=0)
    eng.addpath(str(amm_dir), nargout=0)
    return matlab, eng


def _to_matlab(array, *, column=True):
    array = np.asarray(array, float)
    if array.ndim == 1 and column:
        array = array[:, np.newaxis]
    return array.tolist()


def _matlab_scalar(value):
    return float(value)


def test_fit_spheroid_smoke(opm_raw):
    meg_picks = mne.pick_types(opm_raw.info, meg=True, exclude=[])
    info = pick_info(opm_raw.info, meg_picks)
    pos = np.array([ch["loc"][:3] for ch in info["chs"]], float)
    ori = np.array([ch["loc"][-3:] for ch in info["chs"]], float)
    ori /= np.linalg.norm(ori, axis=1, keepdims=True)
    spheroid = _fit_amm_spheroid(pos, ori)
    assert np.isfinite(spheroid["origin"]).all()
    assert np.isfinite(spheroid["radii"]).all()
    assert spheroid["radii"].min() > 0


def test_compute_proj_amm_smoke(opm_raw):
    projs = compute_proj_amm(opm_raw.info, int_order=2, ext_order=1)
    assert len(projs) == 1
    proj = projs[0]
    assert proj["desc"].startswith("AMM:")
    assert proj["data"]["ncol"] == len(mne.pick_types(opm_raw.info, meg=True, exclude=[]))
    assert proj["data"]["nrow"] > 0
    assert proj["active"] is False


def test_compute_proj_amm_explicit_default_matches_implicit(opm_raw):
    implicit = compute_proj_amm(opm_raw.info, int_order=2, ext_order=1)[0]
    explicit = compute_proj_amm(
        opm_raw.info,
        int_order=2,
        ext_order=1,
        origin="auto",
        origin_frame="meg",
    )[0]
    implicit["active"] = True
    explicit["active"] = True
    meg_names = [opm_raw.ch_names[p] for p in mne.pick_types(opm_raw.info, meg=True, exclude=[])]
    op_implicit, _, _ = make_projector([implicit], meg_names, include_active=True)
    op_explicit, _, _ = make_projector([explicit], meg_names, include_active=True)
    assert_allclose(op_implicit, op_explicit, atol=1e-12)


def test_amm_sensor_geometry_head_frame_transform(opm_raw):
    meg_picks = mne.pick_types(opm_raw.info, meg=True, exclude=[])
    info = pick_info(opm_raw.info, meg_picks)
    theta = np.deg2rad(25.0)
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0, 0.01],
            [np.sin(theta), np.cos(theta), 0.0, -0.02],
            [0.0, 0.0, 1.0, 0.03],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    with info._unlock():
        info["dev_head_t"] = Transform("meg", "head", rot)
    pos_meg, ori_meg = _get_amm_sensor_geometry(info, coord_frame="meg")
    pos_head, ori_head = _get_amm_sensor_geometry(info, coord_frame="head")
    assert_allclose(pos_head, apply_trans(info["dev_head_t"], pos_meg), atol=1e-12)
    assert_allclose(
        ori_head,
        apply_trans(info["dev_head_t"], ori_meg, move=False),
        atol=1e-12,
    )


def test_compute_proj_amm_fixed_origin_meg_head_equivalence(opm_raw):
    meg_picks = mne.pick_types(opm_raw.info, meg=True, exclude=[])
    info = pick_info(opm_raw.info, meg_picks)
    rot = np.array(
        [
            [1.0, 0.0, 0.0, 0.015],
            [0.0, 1.0, 0.0, -0.01],
            [0.0, 0.0, 1.0, 0.02],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    with info._unlock():
        info["dev_head_t"] = Transform("meg", "head", rot)
    pos_meg, _ = _get_amm_sensor_geometry(info, coord_frame="meg")
    origin_meg = np.mean(pos_meg, axis=0)
    origin_head = apply_trans(info["dev_head_t"], origin_meg)
    proj_meg = compute_proj_amm(
        info,
        int_order=2,
        ext_order=1,
        origin=origin_meg,
        origin_frame="meg",
    )[0]
    proj_head = compute_proj_amm(
        info,
        int_order=2,
        ext_order=1,
        origin=origin_head,
        origin_frame="head",
    )[0]
    proj_meg["active"] = True
    proj_head["active"] = True
    op_meg, _, _ = make_projector([proj_meg], info["ch_names"], include_active=True)
    op_head, _, _ = make_projector([proj_head], info["ch_names"], include_active=True)
    assert_allclose(op_meg, op_head, atol=1e-10)


def test_adaptive_multipole_model_projects_meg_only(opm_raw):
    meg_picks = mne.pick_types(opm_raw.info, meg=True, exclude=[])
    stim_picks = mne.pick_types(opm_raw.info, stim=True, exclude=[])
    raw = opm_raw.copy()
    projs = compute_proj_amm(raw.info, int_order=2, ext_order=1)
    proj = deepcopy(projs[0])
    proj["active"] = True
    meg_names = [raw.ch_names[p] for p in meg_picks]
    proj_op, _, _ = make_projector([proj], meg_names, include_active=True)
    want_meg = proj_op @ raw.get_data(picks=meg_picks)
    want_stim = raw.get_data(picks=stim_picks)
    with catch_logging(verbose=True) as log:
        raw_amm = adaptive_multipole_model(raw, int_order=2, ext_order=1)
    log_text = log.getvalue()
    assert "AMM design rank" in log_text
    assert "AMM design condition number" in log_text
    assert "AMM temporal CCA disabled" in log_text
    assert_allclose(raw_amm.get_data(picks=meg_picks), want_meg, atol=1e-12)
    assert_allclose(raw_amm.get_data(picks=stim_picks), want_stim, atol=0.0)
    amm_projs = [proj for proj in raw_amm.info["projs"] if proj["desc"].startswith("AMM:")]
    assert len(amm_projs) == 1
    assert amm_projs[0]["active"] is True


def test_adaptive_multipole_model_interpolate_bads_reconstructs_and_clears(opm_raw):
    raw = opm_raw.copy()
    meg_picks = mne.pick_types(raw.info, meg=True, exclude=[])
    stim_picks = mne.pick_types(raw.info, stim=True, exclude=[])
    bad_meg = raw.ch_names[meg_picks[0]]
    bad_stim = raw.ch_names[stim_picks[0]]
    with raw.info._unlock():
        raw.info["bads"] = [bad_meg, bad_stim]
    raw_amm = adaptive_multipole_model(
        raw,
        int_order=2,
        ext_order=1,
        interpolate_bads=True,
    )
    amm_proj = [proj for proj in raw_amm.info["projs"] if proj["desc"].startswith("AMM:")][0]
    operator = _get_amm_operator(amm_proj)
    assert operator is not None
    want_meg = operator @ raw.get_data(picks=meg_picks)
    assert_allclose(raw_amm.get_data(picks=meg_picks), want_meg, atol=1e-12)
    assert bad_meg not in raw_amm.info["bads"]
    assert bad_stim in raw_amm.info["bads"]
    assert raw_amm._projector is None


def test_adaptive_multipole_model_interpolate_real_bads(opm_bad_raw):
    raw_amm = adaptive_multipole_model(
        opm_bad_raw.copy(),
        int_order=2,
        ext_order=1,
        interpolate_bads=True,
    )
    assert "TS[Z]" not in raw_amm.info["bads"]
    assert "TS[Y]" not in raw_amm.info["bads"]
    assert "TS[X]" not in raw_amm.info["bads"]


def test_adaptive_multipole_model_interpolate_subset_clears_only_picked(opm_bad_raw):
    picks = [
        name
        for name in opm_bad_raw.ch_names
        if name != "TS[X]" and name in set(opm_bad_raw.ch_names[p] for p in mne.pick_types(opm_bad_raw.info, meg=True, exclude=[]))
    ]
    raw_amm = adaptive_multipole_model(
        opm_bad_raw.copy(),
        int_order=2,
        ext_order=1,
        picks=picks,
        interpolate_bads=True,
    )
    assert "TS[Z]" not in raw_amm.info["bads"]
    assert "TS[Y]" not in raw_amm.info["bads"]
    assert "TS[X]" in raw_amm.info["bads"]


def test_compute_proj_amm_interpolate_bads_requires_enough_good_channels(opm_raw):
    info = opm_raw.info.copy()
    meg_names = [opm_raw.ch_names[p] for p in mne.pick_types(opm_raw.info, meg=True, exclude=[])]
    with info._unlock():
        info["bads"] = meg_names[5:]
    with pytest.raises(ValueError, match="Not enough good channel dimensions"):
        compute_proj_amm(info, int_order=2, ext_order=1, interpolate_bads=True)


def test_compute_proj_amm_interpolate_bads_rejects_all_bad(opm_raw):
    info = opm_raw.info.copy()
    meg_names = [opm_raw.ch_names[p] for p in mne.pick_types(opm_raw.info, meg=True, exclude=[])]
    with info._unlock():
        info["bads"] = meg_names
    with pytest.raises(ValueError, match="All picked MEG channels are marked bad"):
        compute_proj_amm(info, int_order=1, ext_order=1, interpolate_bads=True)


def test_adaptive_multipole_model_temporal_cca():
    base_raw = read_raw_fif(opm_fname, preload=False)
    meg_names = [base_raw.ch_names[p] for p in mne.pick_types(base_raw.info, meg=True, exclude=[])]
    info = pick_info(base_raw.info, mne.pick_channels(base_raw.ch_names, meg_names, ordered=True))
    sfreq = 200.0
    with info._unlock():
        info["sfreq"] = sfreq
        info["projs"] = []
        info["bads"] = []
    model = _compute_amm_model(info, int_order=1, ext_order=1)
    p_in = model["projector"]
    p_out = model["external_projector"]
    p_inter = np.eye(info["nchan"]) - p_in - p_out
    p_inter = 0.5 * (p_inter + p_inter.T)
    evals_in, evecs_in = np.linalg.eigh(p_in)
    evals_inter, evecs_inter = np.linalg.eigh(p_inter)
    keep_basis = evecs_in[:, evals_in > 0.5]
    inter_basis = evecs_inter[:, evals_inter > 0.5]
    assert keep_basis.shape[1] >= 2
    assert inter_basis.shape[1] >= 1
    times = np.arange(400) / sfreq
    corr_sig = np.sin(2 * np.pi * 8 * times)
    uncorr_sig = np.sin(2 * np.pi * 13 * times + 0.3)
    data = (
        keep_basis[:, [0]] * corr_sig[np.newaxis, :]
        + 0.5 * keep_basis[:, [1]] * uncorr_sig[np.newaxis, :]
        + inter_basis[:, [0]] * corr_sig[np.newaxis, :]
    )
    raw = RawArray(data, info, verbose="error")
    spatial = adaptive_multipole_model(raw.copy(), int_order=1, ext_order=1, corr_limit=1.0)
    cca = adaptive_multipole_model(raw.copy(), int_order=1, ext_order=1, corr_limit=0.1, window=2.0)
    spatial_coeffs = keep_basis.T @ spatial.get_data()
    cca_coeffs = keep_basis.T @ cca.get_data()
    assert np.linalg.norm(cca_coeffs[0]) < 0.4 * np.linalg.norm(spatial_coeffs[0])
    assert_allclose(cca_coeffs[1], spatial_coeffs[1], rtol=0.05, atol=1e-6)


def test_apply_amm_to_forward_reorders_rows(opm_raw):
    raw_amm = adaptive_multipole_model(opm_raw.copy(), int_order=2, ext_order=1)
    amm_proj = [proj for proj in raw_amm.info["projs"] if proj["desc"].startswith("AMM:")][0]
    row_names = amm_proj["data"]["col_names"][::-1]
    fwd_info = mne.create_info(row_names, raw_amm.info["sfreq"], ch_types="mag")
    sol = np.arange(len(row_names) * 6, dtype=float).reshape(len(row_names), 6)
    sol_grad = np.arange(len(row_names) * 18, dtype=float).reshape(len(row_names), 18)
    forward = Forward(
        dict(
            sol=dict(data=sol.copy(), row_names=row_names, nrow=sol.shape[0], ncol=sol.shape[1]),
            _orig_sol=sol.copy(),
            sol_grad=dict(
                data=sol_grad.copy(),
                row_names=row_names,
                nrow=sol_grad.shape[0],
                ncol=sol_grad.shape[1],
            ),
            _orig_sol_grad=sol_grad.copy(),
            info=fwd_info,
            nchan=len(row_names),
            nsource=2,
            source_ori=FIFF.FIFFV_MNE_FREE_ORI,
        )
    )
    expected, _, _ = make_projector([amm_proj], row_names, include_active=True)
    fwd_amm, raw_inv = apply_amm_to_forward(forward, raw_amm)
    assert_allclose(fwd_amm["sol"]["data"], expected @ sol)
    assert_allclose(fwd_amm["_orig_sol"], expected @ sol)
    assert_allclose(fwd_amm["sol_grad"]["data"], expected @ sol_grad)
    assert not any(proj["desc"].startswith("AMM:") for proj in raw_inv.info["projs"])


def test_apply_amm_to_forward_uses_exact_interpolation_operator(opm_raw):
    raw = opm_raw.copy()
    meg_picks = mne.pick_types(raw.info, meg=True, exclude=[])
    bad_meg = raw.ch_names[meg_picks[0]]
    with raw.info._unlock():
        raw.info["bads"] = [bad_meg]
    raw_amm = adaptive_multipole_model(
        raw,
        int_order=2,
        ext_order=1,
        interpolate_bads=True,
    )
    amm_proj = [proj for proj in raw_amm.info["projs"] if proj["desc"].startswith("AMM:")][0]
    row_names = amm_proj["data"]["col_names"][::-1]
    fwd_info = mne.create_info(row_names, raw_amm.info["sfreq"], ch_types="mag")
    sol = np.arange(len(row_names) * 6, dtype=float).reshape(len(row_names), 6)
    forward = Forward(
        dict(
            sol=dict(data=sol.copy(), row_names=row_names, nrow=sol.shape[0], ncol=sol.shape[1]),
            _orig_sol=sol.copy(),
            sol_grad=None,
            _orig_sol_grad=None,
            info=fwd_info,
            nchan=len(row_names),
            nsource=2,
            source_ori=FIFF.FIFFV_MNE_FREE_ORI,
        )
    )
    expected = _get_amm_operator(amm_proj, row_names)
    fwd_amm, _ = apply_amm_to_forward(forward, raw_amm)
    assert_allclose(fwd_amm["sol"]["data"], expected @ sol)


def test_adaptive_multipole_model_rejects_second_application(opm_raw):
    raw_amm = adaptive_multipole_model(opm_raw.copy(), int_order=2, ext_order=1)
    with pytest.raises(ValueError, match="already contains 1 AMM projector"):
        adaptive_multipole_model(raw_amm, int_order=2, ext_order=1)


def test_apply_amm_to_forward_requires_active_projector(opm_raw):
    raw = opm_raw.copy()
    proj = compute_proj_amm(raw.info, int_order=2, ext_order=1)[0]
    with raw.info._unlock():
        raw.info["projs"].append(proj)
    row_names = proj["data"]["col_names"]
    fwd_info = mne.create_info(row_names, raw.info["sfreq"], ch_types="mag")
    sol = np.arange(len(row_names) * 3, dtype=float).reshape(len(row_names), 3)
    forward = Forward(
        dict(
            sol=dict(data=sol.copy(), row_names=row_names, nrow=sol.shape[0], ncol=sol.shape[1]),
            _orig_sol=sol.copy(),
            sol_grad=None,
            _orig_sol_grad=None,
            info=fwd_info,
            nchan=len(row_names),
            nsource=1,
            source_ori=FIFF.FIFFV_MNE_FREE_ORI,
        )
    )
    with pytest.raises(ValueError, match="stored AMM projector is inactive"):
        apply_amm_to_forward(forward, raw)


def test_apply_amm_to_forward_rejects_duplicate_projectors(opm_raw):
    raw = adaptive_multipole_model(opm_raw.copy(), int_order=2, ext_order=1)
    proj = [proj for proj in raw.info["projs"] if proj["desc"].startswith("AMM:")][0]
    with raw.info._unlock():
        raw.info["projs"].append(deepcopy(proj))
    row_names = proj["data"]["col_names"]
    fwd_info = mne.create_info(row_names, raw.info["sfreq"], ch_types="mag")
    sol = np.arange(len(row_names) * 3, dtype=float).reshape(len(row_names), 3)
    forward = Forward(
        dict(
            sol=dict(data=sol.copy(), row_names=row_names, nrow=sol.shape[0], ncol=sol.shape[1]),
            _orig_sol=sol.copy(),
            sol_grad=None,
            _orig_sol_grad=None,
            info=fwd_info,
            nchan=len(row_names),
            nsource=1,
            source_ori=FIFF.FIFFV_MNE_FREE_ORI,
        )
    )
    with pytest.raises(ValueError, match="Expected exactly one AMM projector"):
        apply_amm_to_forward(forward, raw)


def test_spm_slm_matlab_parity(matlab_env):
    matlab, eng = matlab_env
    theta = np.linspace(0.2, 2.2, 7)
    phi = np.linspace(-0.7, 1.1, 7)
    want = eng.spm_slm(
        matlab.double(_to_matlab(theta)),
        matlab.double(_to_matlab(phi)),
        _matlab_scalar(2),
        nargout=3,
    )
    got = _spm_slm(theta, phi, 2)
    for got_arr, want_arr in zip(got, want):
        assert_allclose(got_arr, np.array(want_arr), rtol=1e-10, atol=1e-10)


def test_spm_epharm_matlab_parity(matlab_env):
    matlab, eng = matlab_env
    v = np.array(
        [
            [-0.02, 0.09, -0.01],
            [0.02, 0.08, 0.03],
            [0.01, 0.10, -0.04],
            [-0.03, 0.11, 0.02],
        ]
    )
    n = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    want = eng.spm_epharm(
        matlab.double(v.tolist()),
        matlab.double(n.tolist()),
        0.11,
        0.09,
        _matlab_scalar(2),
        nargout=1,
    )
    got = _spm_epharm(v, n, 0.11, 0.09, 2)
    assert_allclose(got, np.array(want), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("mode", ("paper", "matlab"))
def test_spm_ipharm_matlab_parity(mode, matlab_env):
    if mode == "paper":
        pytest.skip("Paper mode is intentionally allowed to diverge from MATLAB.")
    matlab, eng = matlab_env
    v = np.array(
        [
            [-0.02, 0.09, -0.01],
            [0.02, 0.08, 0.03],
            [0.01, 0.10, -0.04],
            [-0.03, 0.11, 0.02],
        ]
    )
    n = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    want = eng.spm_ipharm(
        matlab.double(v.tolist()),
        matlab.double(n.tolist()),
        0.11,
        0.09,
        _matlab_scalar(2),
        nargout=1,
    )
    got = _spm_ipharm(v, n, 0.11, 0.09, 2, mode=mode)
    assert_allclose(got, np.array(want), rtol=1e-8, atol=1e-8)
