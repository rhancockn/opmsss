# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

import os
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import mne
from mne.bem import fit_sphere_to_headshape
from mne.channels import make_dig_montage
from mne._fiff.constants import FIFF
from mne._fiff.pick import pick_info
from mne.forward.forward import Forward
from mne.io import RawArray, read_raw_fif
from mne.transforms import Transform, apply_trans
from mne.utils import catch_logging

from opmsss import (
    OPMSSSProjector,
    adaptive_multipole_model,
    apply_amm_to_forward,
    compute_proj_amm,
    read_opmsss_projector,
)
from opmsss._description import _get_opmsss_metadata
from opmsss.amm import (
    _compute_amm_model,
    _fit_amm_spheroid,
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
    engine_id = os.getenv("MATLAB_SHARED_ENGINE", "MATLAB_56305")
    try:
        eng = matlab.engine.connect_matlab(engine_id)
    except Exception as exc:
        pytest.skip(f"{engine_id} unavailable: {exc}")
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


def _make_forward(row_names, sfreq, *, nsource=2, with_grad=False):
    fwd_info = mne.create_info(row_names, sfreq, ch_types="mag")
    sol = np.arange(len(row_names) * (3 * nsource), dtype=float).reshape(len(row_names), 3 * nsource)
    fwd = dict(
        sol=dict(data=sol.copy(), row_names=row_names, nrow=sol.shape[0], ncol=sol.shape[1]),
        _orig_sol=sol.copy(),
        sol_grad=None,
        _orig_sol_grad=None,
        info=fwd_info,
        nchan=len(row_names),
        nsource=nsource,
        source_ori=FIFF.FIFFV_MNE_FREE_ORI,
    )
    if with_grad:
        sol_grad = np.arange(len(row_names) * (9 * nsource), dtype=float).reshape(len(row_names), 9 * nsource)
        fwd["sol_grad"] = dict(
            data=sol_grad.copy(),
            row_names=row_names,
            nrow=sol_grad.shape[0],
            ncol=sol_grad.shape[1],
        )
        fwd["_orig_sol_grad"] = sol_grad.copy()
    return Forward(fwd)


def _raw_rank(data, info):
    raw = RawArray(np.asarray(data, float), info.copy(), verbose="error")
    cov = mne.compute_raw_covariance(raw, verbose="error")
    return mne.compute_rank(cov, info=raw.info, verbose="error")


def _make_synthetic_opm_info(ch_names, pos, ori):
    info = mne.create_info(ch_names, 1000.0, ch_types="mag")
    ref = np.array([1.0, 0.0, 0.0])
    for ch, this_pos, this_ori in zip(info["chs"], pos, ori):
        this_ori = np.asarray(this_ori, float)
        this_ori /= np.linalg.norm(this_ori)
        ex = ref - np.dot(ref, this_ori) * this_ori
        if np.linalg.norm(ex) < 1e-12:
            ref_alt = np.array([0.0, 1.0, 0.0])
            ex = ref_alt - np.dot(ref_alt, this_ori) * this_ori
        ex /= np.linalg.norm(ex)
        ey = np.cross(this_ori, ex)
        ch["coil_type"] = FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2
        ch["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
        ch["loc"][:3] = this_pos
        ch["loc"][3:6] = ex
        ch["loc"][6:9] = ey
        ch["loc"][9:12] = this_ori
    return info


def _get_single_opmsss_meta(info, method):
    metas = [meta for meta in _get_opmsss_metadata(info) if meta.get("method") == method]
    assert len(metas) == 1
    return metas[0]


def _add_headshape_points(info, *, center, radius):
    phi = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    theta = np.linspace(0.35 * np.pi, 0.75 * np.pi, 12)
    hsp = np.array(
        [
            center
            + radius
            * np.array(
                [
                    np.sin(tt) * np.cos(pp),
                    np.sin(tt) * np.sin(pp),
                    np.cos(tt),
                ]
            )
            for pp, tt in zip(phi, theta)
        ],
        float,
    )
    montage = make_dig_montage(
        nasion=center + np.array([0.0, radius, 0.0]),
        lpa=center + np.array([-radius, 0.0, 0.0]),
        rpa=center + np.array([radius, 0.0, 0.0]),
        hsp=hsp,
        coord_frame="head",
    )
    with info._unlock():
        info["dig"] = montage.dig
    return info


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
    projector = compute_proj_amm(opm_raw.info, int_order=2, ext_order=1)
    assert isinstance(projector, OPMSSSProjector)
    assert projector.method == "amm"
    assert projector.operator.shape[0] == len(projector.ch_names)
    assert projector.params["origin_mode"] == "auto"


def test_compute_proj_amm_explicit_default_matches_implicit(opm_raw):
    implicit = compute_proj_amm(opm_raw.info, int_order=2, ext_order=1)
    explicit = compute_proj_amm(
        opm_raw.info,
        int_order=2,
        ext_order=1,
        origin="auto",
        origin_frame="meg",
    )
    assert_allclose(implicit.operator, explicit.operator, atol=1e-12)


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
    pos_meg = np.array([ch["loc"][:3] for ch in info["chs"]], float)
    origin_meg = np.mean(pos_meg, axis=0)
    origin_head = apply_trans(info["dev_head_t"], origin_meg)
    proj_meg = compute_proj_amm(
        info,
        int_order=2,
        ext_order=1,
        origin=origin_meg,
        origin_frame="meg",
    )
    proj_head = compute_proj_amm(
        info,
        int_order=2,
        ext_order=1,
        origin=origin_head,
        origin_frame="head",
    )
    assert_allclose(proj_meg.operator, proj_head.operator, atol=1e-10)


def test_compute_proj_amm_auto_head_uses_headshape_fit(opm_raw):
    meg_picks = mne.pick_types(opm_raw.info, meg=True, exclude=[])
    info = pick_info(opm_raw.info, meg_picks)
    info = _add_headshape_points(
        info,
        center=np.array([0.01, -0.015, 0.04]),
        radius=0.09,
    )
    _, origin_head, _ = fit_sphere_to_headshape(info, units="m", verbose=False)
    projector = compute_proj_amm(
        info,
        int_order=2,
        ext_order=1,
        origin="auto",
        origin_frame="head",
    )
    assert projector.params["origin_mode"] == "auto"
    assert projector.params["origin_frame"] == "head"
    assert_allclose(projector.params["origin"], origin_head, atol=1e-6)


def test_adaptive_multipole_model_auto_head_uses_headshape_fit(opm_raw):
    raw = opm_raw.copy()
    meg_picks = mne.pick_types(raw.info, meg=True, exclude=[])
    info = pick_info(raw.info, meg_picks)
    info = _add_headshape_points(
        info,
        center=np.array([0.005, -0.01, 0.035]),
        radius=0.085,
    )
    with raw.info._unlock():
        raw.info["dig"] = info["dig"]
    _, origin_head, _ = fit_sphere_to_headshape(raw.info, units="m", verbose=False)
    _, projector = adaptive_multipole_model(
        raw,
        int_order=2,
        ext_order=1,
        origin="auto",
        origin_frame="head",
    )
    assert_allclose(projector.params["origin"], origin_head, atol=1e-6)


def test_compute_proj_amm_auto_head_requires_headshape(opm_raw):
    info = pick_info(opm_raw.info, mne.pick_types(opm_raw.info, meg=True, exclude=[]))
    with info._unlock():
        info["dig"] = None
    with pytest.raises((ValueError, RuntimeError), match="at least 4|digitization"):
        compute_proj_amm(
            info,
            int_order=2,
            ext_order=1,
            origin="auto",
            origin_frame="head",
        )


def test_adaptive_multipole_model_projects_meg_only(opm_raw):
    raw = opm_raw.copy()
    meg_picks = mne.pick_types(raw.info, meg=True, exclude=[])
    stim_picks = mne.pick_types(raw.info, stim=True, exclude=[])
    model = _compute_amm_model(
        pick_info(raw.info, meg_picks),
        int_order=2,
        ext_order=1,
    )
    with catch_logging(verbose=True) as log:
        raw_amm, projector = adaptive_multipole_model(raw, int_order=2, ext_order=1)
    log_text = log.getvalue()
    assert "AMM design rank" in log_text
    assert "AMM temporal CCA disabled" in log_text
    assert projector.method == "amm"
    assert_allclose(raw_amm.get_data(picks=meg_picks), model["exact_operator"] @ raw.get_data(picks=meg_picks))
    assert_allclose(raw_amm.get_data(picks=stim_picks), raw.get_data(picks=stim_picks), atol=0.0)
    assert raw_amm.info["projs"] == raw.info["projs"]
    meta = _get_single_opmsss_meta(raw_amm.info, "amm")
    assert meta["rank"] == model["rank"]
    assert_allclose(meta["condition"], model["condition"])
    assert meta["temporal_cca"] is False
    assert meta["int_order"] == 2
    assert meta["ext_order"] == 1
    assert raw_amm._projector is None


def test_adaptive_multipole_model_description_preserves_user_text(opm_raw):
    raw = opm_raw.copy()
    with raw.info._unlock():
        raw.info["description"] = "user-note"
    raw_amm, _ = adaptive_multipole_model(raw, int_order=2, ext_order=1)
    assert "user-note" in str(raw_amm.info["description"])
    meta = _get_single_opmsss_meta(raw_amm.info, "amm")
    assert meta["method"] == "amm"


def test_adaptive_multipole_model_description_roundtrip(tmp_path, opm_raw):
    raw_amm, _ = adaptive_multipole_model(opm_raw.copy(), int_order=2, ext_order=1)
    fname = tmp_path / "amm-raw.fif"
    raw_amm.save(fname, overwrite=True)
    reloaded = read_raw_fif(fname, preload=True)
    meta = _get_single_opmsss_meta(reloaded.info, "amm")
    assert meta["rank"] > 0
    assert np.isfinite(meta["condition"])
    with pytest.raises(ValueError, match="already been applied"):
        adaptive_multipole_model(reloaded, int_order=2, ext_order=1)


def test_adaptive_multipole_model_temporal_metadata(opm_raw):
    raw_amm, _ = adaptive_multipole_model(
        opm_raw.copy(),
        int_order=2,
        ext_order=1,
        corr_limit=0.95,
        window=0.25,
    )
    meta = _get_single_opmsss_meta(raw_amm.info, "amm")
    assert meta["temporal_cca"] is True
    assert meta["corr_limit"] == pytest.approx(0.95)
    assert meta["window"] == pytest.approx(0.25)


def test_adaptive_multipole_model_interpolate_bads_reconstructs_and_clears(opm_raw):
    raw = opm_raw.copy()
    meg_picks = mne.pick_types(raw.info, meg=True, exclude=[])
    stim_picks = mne.pick_types(raw.info, stim=True, exclude=[])
    bad_meg = raw.ch_names[meg_picks[0]]
    bad_stim = raw.ch_names[stim_picks[0]]
    with raw.info._unlock():
        raw.info["bads"] = [bad_meg, bad_stim]
    raw_amm, projector = adaptive_multipole_model(
        raw,
        int_order=2,
        ext_order=1,
        interpolate_bads=True,
    )
    assert projector.params["interpolate_bads"] is True
    assert bad_meg not in raw_amm.info["bads"]
    assert bad_stim in raw_amm.info["bads"]


def test_adaptive_multipole_model_interpolate_real_bads(opm_bad_raw):
    raw_amm, _ = adaptive_multipole_model(
        opm_bad_raw.copy(),
        int_order=2,
        ext_order=1,
        interpolate_bads=True,
    )
    assert "TS[Z]" not in raw_amm.info["bads"]
    assert "TS[Y]" not in raw_amm.info["bads"]
    assert "TS[X]" not in raw_amm.info["bads"]


def test_adaptive_multipole_model_temporal_cca():
    base_raw = read_raw_fif(opm_fname, preload=False)
    meg_names = [base_raw.ch_names[p] for p in mne.pick_types(base_raw.info, meg=True, exclude=[])]
    info = pick_info(base_raw.info, mne.pick_channels(base_raw.ch_names, meg_names, ordered=True))
    sfreq = 200.0
    with info._unlock():
        info["sfreq"] = sfreq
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
    times = np.arange(400) / sfreq
    corr_sig = np.sin(2 * np.pi * 8 * times)
    uncorr_sig = np.sin(2 * np.pi * 13 * times + 0.3)
    data = (
        keep_basis[:, [0]] * corr_sig[np.newaxis, :]
        + 0.5 * keep_basis[:, [1]] * uncorr_sig[np.newaxis, :]
        + inter_basis[:, [0]] * corr_sig[np.newaxis, :]
    )
    raw = RawArray(data, info, verbose="error")
    spatial, _ = adaptive_multipole_model(raw.copy(), int_order=1, ext_order=1, corr_limit=1.0)
    cca, _ = adaptive_multipole_model(raw.copy(), int_order=1, ext_order=1, corr_limit=0.1, window=2.0)
    spatial_coeffs = keep_basis.T @ spatial.get_data()
    cca_coeffs = keep_basis.T @ cca.get_data()
    assert np.linalg.norm(cca_coeffs[0]) < 0.4 * np.linalg.norm(spatial_coeffs[0])
    assert_allclose(cca_coeffs[1], spatial_coeffs[1], rtol=0.05, atol=1e-6)


def test_apply_amm_to_forward_reorders_rows(opm_raw):
    raw_amm, projector = adaptive_multipole_model(opm_raw.copy(), int_order=2, ext_order=1)
    row_names = list(projector.ch_names)[::-1]
    forward = _make_forward(row_names, raw_amm.info["sfreq"], with_grad=True)
    expected = projector.reordered(row_names)
    fwd_amm = apply_amm_to_forward(forward, projector)
    assert_allclose(fwd_amm["sol"]["data"], expected @ forward["sol"]["data"])
    assert_allclose(fwd_amm["_orig_sol"], expected @ forward["_orig_sol"])
    assert_allclose(fwd_amm["sol_grad"]["data"], expected @ forward["sol_grad"]["data"])


def test_amm_projector_file_roundtrip(tmp_path, opm_raw):
    _, projector = adaptive_multipole_model(opm_raw.copy(), int_order=2, ext_order=1)
    fname = tmp_path / "amm-projector.npz"
    projector.save(fname)
    loaded = read_opmsss_projector(fname)
    assert loaded == projector
    forward = _make_forward(projector.ch_names[::-1], opm_raw.info["sfreq"])
    want = projector.apply_to_forward(forward.copy())
    got = loaded.apply_to_forward(forward.copy())
    assert_allclose(got["sol"]["data"], want["sol"]["data"])


def test_amm_projector_file_roundtrip_suffixless(tmp_path, opm_raw):
    _, projector = adaptive_multipole_model(opm_raw.copy(), int_order=2, ext_order=1)
    fname = tmp_path / "amm-projector"
    projector.save(fname)
    assert fname.exists()
    loaded = read_opmsss_projector(fname)
    assert loaded == projector


def test_adaptive_multipole_model_rejects_reapplication(opm_raw):
    raw_amm, _ = adaptive_multipole_model(opm_raw.copy(), int_order=2, ext_order=1)
    with pytest.raises(ValueError, match="already been applied"):
        adaptive_multipole_model(raw_amm, int_order=2, ext_order=1)


def test_adaptive_multipole_model_legacy_and_malformed_description_tags(opm_raw):
    raw_legacy = opm_raw.copy()
    with raw_legacy.info._unlock():
        raw_legacy.info["description"] = "note || opmsss:amm"
    with pytest.raises(ValueError, match="already been applied"):
        adaptive_multipole_model(raw_legacy, int_order=2, ext_order=1)
    raw_bad = opm_raw.copy()
    with raw_bad.info._unlock():
        raw_bad.info["description"] = "opmsss:{bad-json"
    with pytest.raises(ValueError, match="OPM-SSS processing metadata"):
        adaptive_multipole_model(raw_bad, int_order=2, ext_order=1)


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


def test_amm_matlab_parity_processed_rank(matlab_env):
    matlab, eng = matlab_env
    v = np.array(
        [
            [-0.02, 0.09, -0.01],
            [0.02, 0.08, 0.03],
            [0.01, 0.10, -0.04],
            [-0.03, 0.11, 0.02],
            [0.04, 0.07, -0.02],
            [-0.01, 0.12, 0.01],
        ],
        float,
    )
    n = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.2, 0.7, 0.68],
            [-0.6, 0.1, 0.79],
        ],
        float,
    )
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    y = np.arange(v.shape[0] * 400, dtype=float).reshape(v.shape[0], 400) / 10.0
    external = np.array(
        eng.spm_epharm(
            matlab.double(v.tolist()),
            matlab.double(n.tolist()),
            0.11,
            0.09,
            _matlab_scalar(1),
            nargout=1,
        )
    )
    internal = np.array(
        eng.spm_ipharm(
            matlab.double(v.tolist()),
            matlab.double(n.tolist()),
            0.11,
            0.09,
            _matlab_scalar(2),
            nargout=1,
        )
    )
    pout = external @ np.linalg.pinv(external)
    m = np.eye(external.shape[0]) - pout
    want = (m @ internal @ np.linalg.pinv(m @ internal) @ m) @ y

    external_py = _spm_epharm(v, n, 0.11, 0.09, 1)
    internal_py = _spm_ipharm(v, n, 0.11, 0.09, 2, mode="matlab")
    pout_py = external_py @ np.linalg.pinv(external_py)
    m_py = np.eye(external_py.shape[0]) - pout_py
    got = (m_py @ internal_py @ np.linalg.pinv(m_py @ internal_py) @ m_py) @ y
    info = _make_synthetic_opm_info([f"AA{i}[Z]" for i in range(len(v))], v, n)
    assert _raw_rank(got, info) == _raw_rank(want, info)
