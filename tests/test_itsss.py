# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

import os
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import pinv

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
    apply_itsss_to_forward,
    compute_proj_itsss,
    iterated_signal_space_separation,
    read_opmsss_projector,
)
from opmsss._description import _get_opmsss_metadata
from opmsss.amm import _get_amm_sensor_geometry
from opmsss.itsss import (
    _compute_itsss_model,
    _extract_itsss_components,
    _get_itsss_operator,
    _itsss_temporal_tsss,
    _itsss_vslm,
)

root = Path(__file__).resolve().parents[1]
opm_fname = root / "data" / "opm-noise_meg.fif"
opm_bads_fname = root / "data" / "opm-noise-bads_meg.fif"
itsss_dir = root / "docs" / "itsss"
spm_dir = root / "spm" / "toolbox" / "MEEGtools"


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
    eng.addpath(str(itsss_dir), nargout=0)
    eng.addpath(str(spm_dir), nargout=0)
    return matlab, eng


def _matlab_scalar(value):
    return float(value)


def _center_positions(pos):
    return pos - np.mean(pos, axis=0, keepdims=True)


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


def _raw_rank(data, ch_names):
    info = mne.create_info(ch_names, 1000.0, ch_types="mag")
    raw = RawArray(np.asarray(data, float), info, verbose="error")
    cov = mne.compute_raw_covariance(raw, verbose="error")
    return mne.compute_rank(cov, info=raw.info, verbose="error")


def _raw_rank_from_raw(raw):
    cov = mne.compute_raw_covariance(raw, verbose="error")
    return mne.compute_rank(cov, info=raw.info, verbose="error")


def _sample_itsss_inputs(raw):
    meg_picks = mne.pick_types(raw.info, meg=True, exclude=[])
    meg_info = pick_info(raw.info, meg_picks)
    pos, ori = _get_amm_sensor_geometry(meg_info, coord_frame="meg")
    centroid = np.mean(pos, axis=0)
    centered = pos - centroid[np.newaxis, :]
    data = raw.get_data(picks=meg_picks)
    return meg_info, data, centered, ori, centroid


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


def _get_single_opmsss_meta(info, method):
    metas = [meta for meta in _get_opmsss_metadata(info) if meta.get("method") == method]
    assert len(metas) == 1
    return metas[0]


def _make_model_from_geometry(pos, ori, int_order, ext_order, n_iter):
    sin = _itsss_vslm(pos, ori, int_order, regular=False, origin=np.zeros(3))
    sout = _itsss_vslm(pos, ori, ext_order, regular=True, origin=np.zeros(3))
    s = np.concatenate([sin, sout], axis=1)
    col_norms = np.linalg.norm(s, axis=0)
    return dict(
        sin=sin,
        sout=sout,
        s=s,
        sn=s / col_norms[np.newaxis, :],
        col_norms=col_norms,
        int_order=int_order,
        ext_order=ext_order,
        n_iter=n_iter,
        dim_in=sin.shape[1],
    )


def test_compute_proj_itsss_smoke(opm_raw):
    projector = compute_proj_itsss(opm_raw.info, int_order=2, ext_order=1, n_iter=2)
    assert isinstance(projector, OPMSSSProjector)
    assert projector.method == "itsss"
    assert projector.operator.shape == (len(projector.ch_names), len(projector.ch_names))
    assert np.isfinite(projector.operator).all()


def test_compute_proj_itsss_explicit_default_matches_centroid(opm_raw):
    meg_picks = mne.pick_types(opm_raw.info, meg=True, exclude=[])
    info = pick_info(opm_raw.info, meg_picks)
    pos, _ = _get_amm_sensor_geometry(info, coord_frame="meg")
    centroid = np.mean(pos, axis=0)
    implicit = compute_proj_itsss(info, int_order=2, ext_order=1, n_iter=2)
    explicit = compute_proj_itsss(
        info,
        int_order=2,
        ext_order=1,
        n_iter=2,
        origin=centroid,
        origin_frame="meg",
    )
    assert_allclose(_get_itsss_operator(implicit), _get_itsss_operator(explicit), atol=1e-12)


def test_compute_proj_itsss_fixed_origin_meg_head_equivalence(opm_raw):
    meg_picks = mne.pick_types(opm_raw.info, meg=True, exclude=[])
    info = pick_info(opm_raw.info, meg_picks)
    trans = np.array(
        [
            [1.0, 0.0, 0.0, 0.015],
            [0.0, 1.0, 0.0, -0.01],
            [0.0, 0.0, 1.0, 0.02],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    with info._unlock():
        info["dev_head_t"] = Transform("meg", "head", trans)
    pos_meg, _ = _get_amm_sensor_geometry(info, coord_frame="meg")
    origin_meg = np.mean(pos_meg, axis=0)
    origin_head = apply_trans(info["dev_head_t"], origin_meg)
    proj_meg = compute_proj_itsss(
        info,
        int_order=2,
        ext_order=1,
        n_iter=2,
        origin=origin_meg,
        origin_frame="meg",
    )
    proj_head = compute_proj_itsss(
        info,
        int_order=2,
        ext_order=1,
        n_iter=2,
        origin=origin_head,
        origin_frame="head",
    )
    assert_allclose(_get_itsss_operator(proj_meg), _get_itsss_operator(proj_head), atol=1e-10)


def test_compute_proj_itsss_auto_head_uses_headshape_fit(opm_raw):
    meg_picks = mne.pick_types(opm_raw.info, meg=True, exclude=[])
    info = pick_info(opm_raw.info, meg_picks)
    info = _add_headshape_points(
        info,
        center=np.array([0.01, -0.015, 0.04]),
        radius=0.09,
    )
    _, origin_head, _ = fit_sphere_to_headshape(info, units="m", verbose=False)
    projector = compute_proj_itsss(
        info,
        int_order=2,
        ext_order=1,
        n_iter=2,
        origin="auto",
        origin_frame="head",
    )
    assert projector.params["origin_mode"] == "auto"
    assert projector.params["origin_frame"] == "head"
    assert_allclose(projector.params["origin"], origin_head, atol=1e-6)


def test_iterated_signal_space_separation_auto_head_uses_headshape_fit(opm_raw):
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
    _, projector = iterated_signal_space_separation(
        raw,
        int_order=2,
        ext_order=1,
        n_iter=2,
        origin="auto",
        origin_frame="head",
    )
    assert_allclose(projector.params["origin"], origin_head, atol=1e-6)


def test_compute_proj_itsss_auto_head_requires_headshape(opm_raw):
    info = pick_info(opm_raw.info, mne.pick_types(opm_raw.info, meg=True, exclude=[]))
    with info._unlock():
        info["dig"] = None
    with pytest.raises((ValueError, RuntimeError), match="at least 4|digitization"):
        compute_proj_itsss(
            info,
            int_order=2,
            ext_order=1,
            n_iter=2,
            origin="auto",
            origin_frame="head",
        )


def test_iterated_signal_space_separation_projects_meg_only(opm_raw):
    raw = opm_raw.copy()
    meg_picks = mne.pick_types(raw.info, meg=True, exclude=[])
    stim_picks = mne.pick_types(raw.info, stim=True, exclude=[])
    projector = compute_proj_itsss(raw.info, int_order=2, ext_order=1, n_iter=2)
    model = _compute_itsss_model(
        pick_info(raw.info, meg_picks),
        int_order=2,
        ext_order=1,
        n_iter=2,
    )
    want_meg = projector.operator @ raw.get_data(picks=meg_picks)
    want_stim = raw.get_data(picks=stim_picks)
    with catch_logging(verbose=True) as log:
        raw_sss, returned = iterated_signal_space_separation(
            raw, int_order=2, ext_order=1, n_iter=2, corr_limit=1.0
        )
    log_text = log.getvalue()
    assert "itSSS design rank" in log_text
    assert "itSSS temporal tSSS disabled" in log_text
    assert returned.method == "itsss"
    assert_allclose(raw_sss.get_data(picks=meg_picks), want_meg, atol=1e-12)
    assert_allclose(raw_sss.get_data(picks=stim_picks), want_stim, atol=0.0)
    meta = _get_single_opmsss_meta(raw_sss.info, "itsss")
    assert meta["rank"] == model["projector_rank"]
    assert_allclose(meta["condition"], model["projector_condition"])
    assert meta["temporal_tsss"] is False
    assert meta["int_order"] == 2
    assert meta["ext_order"] == 1
    assert raw_sss._projector is None


def test_iterated_signal_space_separation_description_preserves_user_text(opm_raw):
    raw = opm_raw.copy()
    with raw.info._unlock():
        raw.info["description"] = "user-note"
    raw_sss, _ = iterated_signal_space_separation(raw, int_order=2, ext_order=1, n_iter=2)
    assert "user-note" in str(raw_sss.info["description"])
    meta = _get_single_opmsss_meta(raw_sss.info, "itsss")
    assert meta["method"] == "itsss"


def test_iterated_signal_space_separation_description_roundtrip(tmp_path, opm_raw):
    raw_sss, _ = iterated_signal_space_separation(
        opm_raw.copy(),
        int_order=2,
        ext_order=1,
        n_iter=2,
    )
    fname = tmp_path / "itsss-raw.fif"
    raw_sss.save(fname, overwrite=True)
    reloaded = read_raw_fif(fname, preload=True)
    meta = _get_single_opmsss_meta(reloaded.info, "itsss")
    assert meta["rank"] > 0
    assert np.isfinite(meta["condition"])
    with pytest.raises(ValueError, match="already been applied"):
        iterated_signal_space_separation(reloaded, int_order=2, ext_order=1, n_iter=2)


def test_iterated_signal_space_separation_temporal_metadata(opm_raw):
    raw_sss, _ = iterated_signal_space_separation(
        opm_raw.copy(),
        int_order=2,
        ext_order=1,
        n_iter=2,
        corr_limit=0.95,
    )
    meta = _get_single_opmsss_meta(raw_sss.info, "itsss")
    assert meta["temporal_tsss"] is True
    assert meta["corr_limit"] == pytest.approx(0.95)


def test_iterated_signal_space_separation_interpolate_bads_reconstructs_and_clears(opm_raw):
    raw = opm_raw.copy()
    meg_picks = mne.pick_types(raw.info, meg=True, exclude=[])
    stim_picks = mne.pick_types(raw.info, stim=True, exclude=[])
    bad_meg = raw.ch_names[meg_picks[0]]
    bad_stim = raw.ch_names[stim_picks[0]]
    with raw.info._unlock():
        raw.info["bads"] = [bad_meg, bad_stim]
    raw_sss, projector = iterated_signal_space_separation(
        raw,
        int_order=2,
        ext_order=1,
        n_iter=2,
        interpolate_bads=True,
    )
    want_meg = projector.operator @ raw.get_data(picks=meg_picks)
    assert_allclose(raw_sss.get_data(picks=meg_picks), want_meg, atol=1e-12)
    assert bad_meg not in raw_sss.info["bads"]
    assert bad_stim in raw_sss.info["bads"]


def test_iterated_signal_space_separation_interpolate_real_bads(opm_bad_raw):
    raw_sss, _ = iterated_signal_space_separation(
        opm_bad_raw.copy(),
        int_order=2,
        ext_order=1,
        n_iter=2,
        interpolate_bads=True,
    )
    assert "TS[Z]" not in raw_sss.info["bads"]
    assert "TS[Y]" not in raw_sss.info["bads"]
    assert "TS[X]" not in raw_sss.info["bads"]


def test_iterated_signal_space_separation_interpolate_subset_clears_only_picked(opm_bad_raw):
    picks = [
        name
        for name in opm_bad_raw.ch_names
        if name != "TS[X]" and name in set(opm_bad_raw.ch_names[p] for p in mne.pick_types(opm_bad_raw.info, meg=True, exclude=[]))
    ]
    raw_sss, _ = iterated_signal_space_separation(
        opm_bad_raw.copy(),
        int_order=2,
        ext_order=1,
        n_iter=2,
        picks=picks,
        interpolate_bads=True,
    )
    assert "TS[Z]" not in raw_sss.info["bads"]
    assert "TS[Y]" not in raw_sss.info["bads"]
    assert "TS[X]" in raw_sss.info["bads"]


def test_compute_proj_itsss_interpolate_bads_requires_enough_good_channels(opm_raw):
    info = opm_raw.info.copy()
    meg_names = [opm_raw.ch_names[p] for p in mne.pick_types(opm_raw.info, meg=True, exclude=[])]
    with info._unlock():
        info["bads"] = meg_names[5:]
    with pytest.raises(ValueError, match="Not enough good channel dimensions"):
        compute_proj_itsss(info, int_order=2, ext_order=1, n_iter=2, interpolate_bads=True)


def test_compute_proj_itsss_interpolate_bads_rejects_all_bad(opm_raw):
    info = opm_raw.info.copy()
    meg_names = [opm_raw.ch_names[p] for p in mne.pick_types(opm_raw.info, meg=True, exclude=[])]
    with info._unlock():
        info["bads"] = meg_names
    with pytest.raises(ValueError, match="All picked MEG channels are marked bad"):
        compute_proj_itsss(info, int_order=1, ext_order=1, n_iter=2, interpolate_bads=True)


def test_iterated_signal_space_separation_temporal_tsss():
    base_raw = read_raw_fif(opm_fname, preload=False)
    meg_names = [base_raw.ch_names[p] for p in mne.pick_types(base_raw.info, meg=True, exclude=[])]
    info = pick_info(base_raw.info, mne.pick_channels(base_raw.ch_names, meg_names, ordered=True))
    sfreq = 200.0
    with info._unlock():
        info["sfreq"] = sfreq
        info["bads"] = []
    model = _compute_itsss_model(info, int_order=2, ext_order=1, n_iter=2, origin=np.zeros(3))
    times = np.arange(400) / sfreq
    corr_sig = np.sin(2 * np.pi * 8 * times)
    uncorr_sig = np.sin(2 * np.pi * 13 * times + 0.3)
    data = (
        model["sin"][:, [0]] * corr_sig[np.newaxis, :]
        + 0.5 * model["sin"][:, [1]] * uncorr_sig[np.newaxis, :]
        + model["sout"][:, [0]] * corr_sig[np.newaxis, :]
    )
    raw = RawArray(data, info, verbose="error")
    spatial, _ = iterated_signal_space_separation(
        raw.copy(),
        int_order=2,
        ext_order=1,
        n_iter=2,
        origin=np.zeros(3),
        corr_limit=1.0,
        mode="matlab",
    )
    temporal, _ = iterated_signal_space_separation(
        raw.copy(),
        int_order=2,
        ext_order=1,
        n_iter=2,
        origin=np.zeros(3),
        corr_limit=0.1,
        mode="matlab",
    )
    coeff_spatial = pinv(model["sin"][:, :2]) @ spatial.get_data()
    coeff_temporal = pinv(model["sin"][:, :2]) @ temporal.get_data()
    assert np.linalg.norm(coeff_temporal[0]) < 0.4 * np.linalg.norm(coeff_spatial[0])
    assert_allclose(coeff_temporal[1], coeff_spatial[1], rtol=0.05, atol=1e-6)


def test_iterated_signal_space_separation_temporal_paper_warns_and_matches_matlab():
    base_raw = read_raw_fif(opm_fname, preload=False)
    meg_names = [base_raw.ch_names[p] for p in mne.pick_types(base_raw.info, meg=True, exclude=[])]
    info = pick_info(base_raw.info, mne.pick_channels(base_raw.ch_names, meg_names, ordered=True))
    with info._unlock():
        info["sfreq"] = 200.0
        info["bads"] = []
    rng = np.random.RandomState(0)
    data = rng.randn(info["nchan"], 400)
    raw = RawArray(data, info, verbose="error")
    with pytest.warns(RuntimeWarning, match="effective MATLAB reference"):
        paper, _ = iterated_signal_space_separation(
            raw.copy(),
            int_order=2,
            ext_order=1,
            n_iter=2,
            origin=np.zeros(3),
            corr_limit=0.1,
            mode="paper",
        )
    matlab, _ = iterated_signal_space_separation(
        raw.copy(),
        int_order=2,
        ext_order=1,
        n_iter=2,
        origin=np.zeros(3),
        corr_limit=0.1,
        mode="matlab",
    )
    assert_allclose(paper.get_data(), matlab.get_data(), atol=1e-12)


def test_apply_itsss_to_forward_reorders_rows(opm_raw):
    raw_sss, projector = iterated_signal_space_separation(opm_raw.copy(), int_order=2, ext_order=1, n_iter=2)
    row_names = list(projector.ch_names)[::-1]
    forward = _make_forward(row_names, raw_sss.info["sfreq"], with_grad=True)
    expected = _get_itsss_operator(projector, row_names)
    fwd_sss = apply_itsss_to_forward(forward, projector)
    assert_allclose(fwd_sss["sol"]["data"], expected @ forward["sol"]["data"])
    assert_allclose(fwd_sss["_orig_sol"], expected @ forward["_orig_sol"])
    assert_allclose(fwd_sss["sol_grad"]["data"], expected @ forward["sol_grad"]["data"])


def test_itsss_projector_file_roundtrip(tmp_path, opm_raw):
    _, projector = iterated_signal_space_separation(
        opm_raw.copy(),
        int_order=2,
        ext_order=1,
        n_iter=2,
    )
    fname = tmp_path / "itsss-projector.npz"
    projector.save(fname)
    loaded = read_opmsss_projector(fname)
    assert loaded.method == projector.method
    assert loaded.ch_names == projector.ch_names
    assert_allclose(loaded.operator, projector.operator)
    forward = _make_forward(projector.ch_names[::-1], opm_raw.info["sfreq"], with_grad=True)
    want = projector.apply_to_forward(forward.copy())
    got = loaded.apply_to_forward(forward.copy())
    assert_allclose(got["sol"]["data"], want["sol"]["data"])


def test_itsss_projector_file_roundtrip_suffixless(tmp_path, opm_raw):
    _, projector = iterated_signal_space_separation(
        opm_raw.copy(),
        int_order=2,
        ext_order=1,
        n_iter=2,
    )
    fname = tmp_path / "itsss-projector"
    projector.save(fname)
    assert fname.exists()
    loaded = read_opmsss_projector(fname)
    assert loaded == projector


def test_iterated_signal_space_separation_rejects_reapplication(opm_raw):
    raw_sss, _ = iterated_signal_space_separation(opm_raw.copy(), int_order=2, ext_order=1, n_iter=2)
    with pytest.raises(ValueError, match="already been applied"):
        iterated_signal_space_separation(raw_sss, int_order=2, ext_order=1, n_iter=2)


def test_iterated_signal_space_separation_legacy_and_malformed_description_tags(opm_raw):
    raw_legacy = opm_raw.copy()
    with raw_legacy.info._unlock():
        raw_legacy.info["description"] = "note || opmsss:itsss"
    with pytest.raises(ValueError, match="already been applied"):
        iterated_signal_space_separation(raw_legacy, int_order=2, ext_order=1, n_iter=2)
    raw_bad = opm_raw.copy()
    with raw_bad.info._unlock():
        raw_bad.info["description"] = "opmsss:{bad-json"
    with pytest.raises(ValueError, match="OPM-SSS processing metadata"):
        iterated_signal_space_separation(raw_bad, int_order=2, ext_order=1, n_iter=2)


@pytest.mark.parametrize("regular", (True, False))
def test_itsss_vslm_matlab_parity(matlab_env, regular):
    matlab, eng = matlab_env
    pos = np.array(
        [
            [-0.02, 0.09, -0.01],
            [0.02, 0.08, 0.03],
            [0.01, 0.10, -0.04],
            [-0.03, 0.11, 0.02],
        ]
    )
    ori = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    pos = _center_positions(pos)
    want = eng.spm_opm_vslm(
        {
            "v": matlab.double(pos.tolist()),
            "o": matlab.double(ori.tolist()),
            "li": _matlab_scalar(2),
            "reg": _matlab_scalar(1 if regular else 0),
        },
        nargout=1,
    )
    got = _itsss_vslm(pos, ori, 2, regular=regular, origin=np.zeros(3))
    assert_allclose(got, np.array(want), rtol=1e-10, atol=1e-10)


def test_tsss_opm_matlab_parity_spatial(matlab_env):
    matlab, eng = matlab_env
    pos = np.array(
        [
            [-0.02, 0.09, -0.01],
            [0.02, 0.08, 0.03],
            [0.01, 0.10, -0.04],
            [-0.03, 0.11, 0.02],
            [0.04, 0.07, -0.02],
            [-0.01, 0.12, 0.01],
        ]
    )
    ori = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.2, 0.7, 0.68],
            [-0.6, 0.1, 0.79],
        ]
    )
    ori /= np.linalg.norm(ori, axis=1, keepdims=True)
    pos = _center_positions(pos)
    model = _make_model_from_geometry(pos, ori, 1, 1, 5)
    times = np.linspace(0, 1, 400, endpoint=False)
    phi = (
        model["sin"][:, [0]] * np.sin(2 * np.pi * 7 * times)[np.newaxis, :]
        + model["sin"][:, [1]] * np.cos(2 * np.pi * 11 * times)[np.newaxis, :]
        + model["sin"][:, [2]] * np.sin(2 * np.pi * 17 * times + 0.3)[np.newaxis, :]
        + model["sout"][:, [0]] * np.cos(2 * np.pi * 5 * times + 0.1)[np.newaxis, :]
        + model["sout"][:, [1]] * np.sin(2 * np.pi * 13 * times + 0.2)[np.newaxis, :]
    )
    want = eng.tSSS_opm(
        matlab.double(phi.tolist()),
        matlab.double(pos.tolist()),
        matlab.double(ori.tolist()),
        _matlab_scalar(1),
        _matlab_scalar(1),
        _matlab_scalar(0),
        0.95,
        nargout=1,
    )
    _, _, _, _, phi_in, phi_out, phi_rec = _extract_itsss_components(model, phi)
    assert_allclose(model["sin"], np.array(want["Sin"]), rtol=1e-10, atol=1e-10)
    assert_allclose(model["sout"], np.array(want["Sout"]), rtol=1e-10, atol=1e-10)
    assert_allclose(model["sn"], np.array(want["Sn"]), rtol=1e-10, atol=1e-10)
    assert_allclose(phi_in, np.array(want["phi_in"]), rtol=1e-10, atol=1e-10)
    assert_allclose(phi_out, np.array(want["phi_out"]), rtol=1e-10, atol=1e-10)
    assert_allclose(phi_rec, np.array(want["phi_rec"]), rtol=1e-10, atol=1e-10)
    ch_names = [f"AA{i}[Z]" for i in range(pos.shape[0])]
    assert _raw_rank(phi_in, ch_names) == _raw_rank(np.array(want["phi_in"]), ch_names)


def test_tsss_opm_matlab_parity_temporal(matlab_env):
    matlab, eng = matlab_env
    pos = np.array(
        [
            [-0.02, 0.09, -0.01],
            [0.02, 0.08, 0.03],
            [0.01, 0.10, -0.04],
            [-0.03, 0.11, 0.02],
            [0.04, 0.07, -0.02],
            [-0.01, 0.12, 0.01],
        ]
    )
    ori = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.2, 0.7, 0.68],
            [-0.6, 0.1, 0.79],
        ]
    )
    ori /= np.linalg.norm(ori, axis=1, keepdims=True)
    pos = _center_positions(pos)
    times = np.linspace(0, 1, 400, endpoint=False)
    model = _make_model_from_geometry(pos, ori, 1, 1, 5)
    phi = (
        model["sin"][:, [0]] * np.sin(2 * np.pi * 8 * times)[np.newaxis, :]
        + model["sout"][:, [0]] * np.sin(2 * np.pi * 8 * times)[np.newaxis, :]
    )
    want = eng.tSSS_opm(
        matlab.double(phi.tolist()),
        matlab.double(pos.tolist()),
        matlab.double(ori.tolist()),
        _matlab_scalar(1),
        _matlab_scalar(1),
        _matlab_scalar(1),
        0.1,
        nargout=1,
    )
    _, _, _, _, phi_in, phi_out, _ = _extract_itsss_components(model, phi)
    got, _ = _itsss_temporal_tsss(phi, phi_in, phi_out, corr_limit=0.1, mode="matlab")
    assert_allclose(got, np.array(want["tSSS"]), rtol=1e-10, atol=1e-10)
    ch_names = [f"AA{i}[Z]" for i in range(pos.shape[0])]
    assert _raw_rank(got, ch_names) == _raw_rank(np.array(want["tSSS"]), ch_names)


@pytest.mark.parametrize("do_tsss", (False, True))
def test_itsss_sample_data_matlab_python_rank_parity(matlab_env, opm_raw, do_tsss):
    matlab, eng = matlab_env
    meg_names = [opm_raw.ch_names[p] for p in mne.pick_types(opm_raw.info, meg=True, exclude=[])]
    raw_meg = opm_raw.copy().pick(meg_names)
    meg_info, data, pos, ori, centroid = _sample_itsss_inputs(opm_raw)
    corr_limit = 0.95
    want = eng.tSSS_opm(
        matlab.double(data.tolist()),
        matlab.double(pos.tolist()),
        matlab.double(ori.tolist()),
        _matlab_scalar(8),
        _matlab_scalar(3),
        _matlab_scalar(1 if do_tsss else 0),
        corr_limit,
        nargout=1,
    )
    matlab_data = np.array(want["tSSS" if do_tsss else "phi_in"])
    raw_matlab = RawArray(matlab_data, meg_info.copy(), verbose="error")
    raw_python, _ = iterated_signal_space_separation(
        raw_meg,
        int_order=8,
        ext_order=3,
        n_iter=5,
        corr_limit=corr_limit if do_tsss else 1.0,
        origin=centroid,
        origin_frame="meg",
        copy=True,
    )
    assert _raw_rank_from_raw(raw_python) == _raw_rank_from_raw(raw_matlab)
