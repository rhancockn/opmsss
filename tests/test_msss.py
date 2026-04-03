# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

import os
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import pinv

import mne
from mne._fiff.constants import FIFF
from mne._fiff.pick import pick_info
from mne.forward.forward import Forward
from mne.io import read_raw_fif
from mne.surface import _tessellate_sphere_surf
from mne.transforms import Transform, apply_trans
from mne.utils import catch_logging

from opmsss import (
    OPMSSSProjector,
    apply_msss_to_forward,
    compute_proj_msss,
    multiorigin_signal_space_separation,
    optimize_msss_origins,
    read_opmsss_projector,
)
from opmsss._description import _get_opmsss_metadata
from opmsss.msss import (
    _MAG_D,
    _complex_spharm,
    _compute_msss_model,
    _get_msss_operator,
    _get_msss_sensor_geometry,
    _vsh_basis,
    _vsh_modified,
)

root = Path(__file__).resolve().parents[1]
opm_fname = root / "data" / "opm-noise_meg.fif"
msss_dir = root / "docs" / "msss" / "refined_SSS_methods_onscalp_MEG" / "SSS_function"
matlab_test_dir = root / "tests" / "matlab"


@pytest.fixture(scope="module")
def opm_raw():
    raw = read_raw_fif(opm_fname, preload=False)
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
    eng.addpath(str(msss_dir), nargout=0)
    eng.addpath(str(matlab_test_dir), nargout=0)
    return matlab, eng


def _sample_origins(info, *, frame="meg"):
    meg_picks = mne.pick_types(info, meg=True, exclude=[])
    info = pick_info(info, meg_picks)
    pos, _, _, _ = _get_msss_sensor_geometry(info, coord_frame=frame)
    center = np.mean(pos, axis=0)
    delta = np.array([[0.0, -0.01, 0.0], [0.0, 0.01, 0.0]])
    return center + delta


def _get_single_opmsss_meta(info, method):
    metas = [meta for meta in _get_opmsss_metadata(info) if meta.get("method") == method]
    assert len(metas) == 1
    return metas[0]


def _matlab_parity_geometry():
    pos = np.array(
        [
            [-0.028, 0.087, -0.014],
            [0.021, 0.083, 0.026],
            [0.013, 0.104, -0.031],
            [-0.033, 0.109, 0.018],
            [0.039, 0.072, -0.017],
            [-0.014, 0.119, 0.012],
        ],
        float,
    )
    ez = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.3, 0.1, np.sqrt(0.9)],
            [-0.2, 0.25, np.sqrt(0.8975)],
            [0.15, -0.3, np.sqrt(0.8875)],
            [-0.35, -0.1, np.sqrt(0.8675)],
            [0.22, -0.18, np.sqrt(0.9192)],
        ],
        float,
    )
    ex = np.zeros_like(ez)
    ey = np.zeros_like(ez)
    for idx, zz in enumerate(ez):
        ref = np.array([1.0, 0.0, 0.0]) if abs(np.dot(zz, [1.0, 0.0, 0.0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        xx = ref - np.dot(ref, zz) * zz
        xx /= np.linalg.norm(xx)
        ex[idx] = xx
        ey[idx] = np.cross(zz, xx)
    origins = np.array([[0.0, -0.01, 0.0], [0.0, 0.01, 0.0]], float)
    return pos, ex, ey, ez, origins


def _make_forward(row_names, sfreq):
    fwd_info = mne.create_info(row_names, sfreq, ch_types="mag")
    sol = np.arange(len(row_names) * 6, dtype=float).reshape(len(row_names), 6)
    sol_grad = np.arange(len(row_names) * 18, dtype=float).reshape(len(row_names), 18)
    return Forward(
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


def _raw_rank(data, ch_names):
    info = mne.create_info(ch_names, 1000.0, ch_types="mag")
    data = np.real_if_close(data, tol=1000)
    if np.iscomplexobj(data):
        data = data.real
    raw = mne.io.RawArray(np.asarray(data, float), info, verbose="error")
    cov = mne.compute_raw_covariance(raw, verbose="error")
    return mne.compute_rank(cov, info=raw.info, verbose="error")


def test_optimize_msss_origins_synthetic_spheres(opm_raw):
    scalp = _tessellate_sphere_surf(3, rad=0.10)
    inner = _tessellate_sphere_surf(3, rad=0.08)
    origins = optimize_msss_origins(opm_raw.info, scalp, inner)
    assert origins.shape == (2, 3)
    assert np.all(np.linalg.norm(origins, axis=1) < 0.10)


def test_optimize_msss_origins_head_meg_equivalence(opm_raw):
    info = opm_raw.info.copy()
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
    scalp = _tessellate_sphere_surf(2, rad=0.10)
    inner = _tessellate_sphere_surf(2, rad=0.08)
    origins_head = optimize_msss_origins(info, scalp, inner, out_frame="head")
    origins_meg = optimize_msss_origins(info, scalp, inner, out_frame="meg")
    head_dev_t = Transform("head", "meg", np.linalg.inv(trans))
    assert_allclose(origins_meg, apply_trans(head_dev_t, origins_head), atol=5e-4)


def test_compute_proj_msss_smoke(opm_raw):
    projector = compute_proj_msss(
        opm_raw.info,
        int_order=2,
        ext_order=1,
        origins=_sample_origins(opm_raw.info),
    )
    assert isinstance(projector, OPMSSSProjector)
    assert projector.method == "msss"
    assert projector.operator.shape == (len(projector.ch_names), len(projector.ch_names))
    assert np.isfinite(projector.operator).all()


def test_compute_proj_msss_operator_matches_manual(opm_raw):
    meg_picks = mne.pick_types(opm_raw.info, meg=True, exclude=[])
    info = pick_info(opm_raw.info, meg_picks)
    origins = _sample_origins(info)
    model = _compute_msss_model(
        info,
        int_order=2,
        ext_order=1,
        origins=origins,
        threshold=0.005,
    )
    manual = np.concatenate(
        [model["snin"], np.zeros((info["nchan"], model["snout"].shape[1]))], axis=1
    ) @ pinv(np.concatenate([model["snin"], model["snout"]], axis=1))
    assert_allclose(model["projector"], manual, atol=1e-12)


def test_multiorigin_signal_space_separation_projects_meg_only(opm_raw):
    raw = opm_raw.copy()
    meg_picks = mne.pick_types(raw.info, meg=True, exclude=[])
    stim_picks = mne.pick_types(raw.info, stim=True, exclude=[])
    projector = compute_proj_msss(
        raw.info,
        int_order=2,
        ext_order=1,
        origins=_sample_origins(raw.info),
    )
    want_meg = projector.operator @ raw.get_data(picks=meg_picks)
    want_stim = raw.get_data(picks=stim_picks)
    with catch_logging(verbose=True) as log:
        raw_sss, returned = multiorigin_signal_space_separation(
            raw,
            int_order=2,
            ext_order=1,
            origins=_sample_origins(raw.info),
        )
    log_text = log.getvalue()
    assert "mSSS design rank" in log_text
    assert returned.method == "msss"
    assert_allclose(raw_sss.get_data(picks=meg_picks), want_meg, atol=1e-12)
    assert_allclose(raw_sss.get_data(picks=stim_picks), want_stim, atol=0.0)
    assert _get_single_opmsss_meta(raw_sss.info, "msss")["method"] == "msss"
    assert raw_sss._projector is None


def test_apply_msss_to_forward_reorders_rows(opm_raw):
    raw_sss, projector = multiorigin_signal_space_separation(
        opm_raw.copy(),
        int_order=2,
        ext_order=1,
        origins=_sample_origins(opm_raw.info),
    )
    row_names = list(projector.ch_names)[::-1]
    forward = _make_forward(row_names, raw_sss.info["sfreq"])
    expected = _get_msss_operator(projector, row_names)
    fwd_sss = apply_msss_to_forward(forward, projector)
    assert_allclose(fwd_sss["sol"]["data"], expected @ forward["sol"]["data"])
    assert_allclose(fwd_sss["_orig_sol"], expected @ forward["_orig_sol"])
    assert_allclose(fwd_sss["sol_grad"]["data"], expected @ forward["sol_grad"]["data"])


def test_compute_proj_msss_optimize_requires_surfaces(opm_raw):
    with pytest.raises(ValueError, match="requires both scalp_surf and inner_skull_surf"):
        compute_proj_msss(opm_raw.info, int_order=2, ext_order=1)


def test_compute_proj_msss_rejects_nonfinite_origins(opm_raw):
    with pytest.raises(ValueError, match="origins must be finite"):
        compute_proj_msss(
            opm_raw.info,
            int_order=2,
            ext_order=1,
            origins=np.array([[np.nan, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        )


def test_msss_drops_near_null_external_columns():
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
    ex = np.tile([[1.0, 0.0, 0.0]], (len(pos), 1))
    ey = np.tile([[0.0, 1.0, 0.0]], (len(pos), 1))
    ez = np.tile([[0.0, 0.0, 1.0]], (len(pos), 1))
    info = mne.create_info([f"BB{i}[{axis}]" for i, axis in enumerate("XYZXYZ")], 1000.0, ch_types="mag")
    for idx, ch in enumerate(info["chs"]):
        ch["coil_type"] = FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2
        ch["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
        ch["loc"][:3] = pos[idx]
        ch["loc"][3:6] = ex[idx]
        ch["loc"][6:9] = ey[idx]
        ch["loc"][9:12] = ez[idx]
    with catch_logging(verbose=True) as log:
        model = _compute_msss_model(
            info,
            int_order=2,
            ext_order=1,
            origins=np.array([[0.0, -0.01, 0.0], [0.0, 0.01, 0.0]]),
            threshold=0.005,
        )
    assert model["snout"].shape[1] < 3
    assert "dropped" in log.getvalue()


def test_msss_projector_file_roundtrip(tmp_path, opm_raw):
    _, projector = multiorigin_signal_space_separation(
        opm_raw.copy(),
        int_order=2,
        ext_order=1,
        origins=_sample_origins(opm_raw.info),
    )
    fname = tmp_path / "msss-projector.npz"
    projector.save(fname)
    loaded = read_opmsss_projector(fname)
    assert loaded.method == projector.method
    assert loaded.ch_names == projector.ch_names
    assert_allclose(loaded.operator, projector.operator)
    forward = _make_forward(projector.ch_names[::-1], opm_raw.info["sfreq"])
    want = projector.apply_to_forward(forward.copy())
    got = loaded.apply_to_forward(forward.copy())
    assert_allclose(got["sol"]["data"], want["sol"]["data"])


def test_msss_projector_file_roundtrip_suffixless(tmp_path, opm_raw):
    _, projector = multiorigin_signal_space_separation(
        opm_raw.copy(),
        int_order=2,
        ext_order=1,
        origins=_sample_origins(opm_raw.info),
    )
    fname = tmp_path / "msss-projector"
    projector.save(fname)
    assert fname.exists()
    loaded = read_opmsss_projector(fname)
    assert loaded == projector


def test_multiorigin_signal_space_separation_rejects_reapplication(opm_raw):
    raw_sss, _ = multiorigin_signal_space_separation(
        opm_raw.copy(),
        int_order=2,
        ext_order=1,
        origins=_sample_origins(opm_raw.info),
    )
    with pytest.raises(ValueError, match="already been applied"):
        multiorigin_signal_space_separation(
            raw_sss,
            int_order=2,
            ext_order=1,
            origins=_sample_origins(opm_raw.info),
        )


def test_msss_spharm_matlab_parity(matlab_env):
    _, eng = matlab_env
    for theta, phi in ((1.2, -0.7), (0.9, 1.1), (2.2, -2.5)):
        for degree in (1, 2):
            for order in range(-degree, degree + 1):
                want = complex(eng.spharm(float(theta), float(phi), float(degree), float(order), nargout=1))
                got = _complex_spharm(theta, phi, degree, order)
                assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("regular, func_name", ((False, "vsh_modified_in"), (True, "vsh_modified_out")))
def test_msss_vsh_modified_matlab_parity(matlab_env, regular, func_name):
    _, eng = matlab_env
    for theta, phi in ((1.2, -0.7), (0.9, 1.1)):
        for degree in (1, 2):
            for order in range(-degree, degree + 1):
                want = np.array(
                    getattr(eng, func_name)(
                        float(theta), float(phi), float(degree), float(order), nargout=1
                    )
                ).ravel()
                got = _vsh_modified(theta, phi, degree, order, regular=regular)
                assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_msss_sin_vsh_basis_matlab_parity(matlab_env):
    matlab, eng = matlab_env
    pos = np.array(
        [
            [-0.02, 0.09, -0.01],
            [0.02, 0.08, 0.03],
            [0.01, 0.10, -0.04],
            [-0.03, 0.11, 0.02],
        ]
    )
    ex = np.tile([[1.0, 0.0, 0.0]], (len(pos), 1))
    ey = np.tile([[0.0, 1.0, 0.0]], (len(pos), 1))
    ez = np.tile([[0.0, 0.0, 1.0]], (len(pos), 1))
    origin = np.array([0.0, -0.01, 0.0])
    want_basis, want_norm = eng.Sin_vsh_vv(
        matlab.double(origin[:, np.newaxis].tolist()),
        matlab.double(pos.T.tolist()),
        matlab.double(ex.T.tolist()),
        matlab.double(ey.T.tolist()),
        matlab.double(ez.T.tolist()),
        matlab.double(np.ones((1, len(pos))).tolist()),
        float(2),
        nargout=2,
    )
    got_basis, got_norm = _vsh_basis(pos, ex, ey, ez, 2, regular=False, origin=origin)
    assert_allclose(got_basis, np.array(want_basis), rtol=1e-12, atol=1e-12)
    assert_allclose(got_norm, np.array(want_norm), rtol=1e-12, atol=1e-12)


def test_msss_sout_vsh_basis_matlab_parity(matlab_env):
    matlab, eng = matlab_env
    pos, ex, ey, ez, _ = _matlab_parity_geometry()
    want_basis, want_norm = eng.Sout_vsh_vv(
        matlab.double(np.zeros((3, 1)).tolist()),
        matlab.double(pos.T.tolist()),
        matlab.double(ex.T.tolist()),
        matlab.double(ey.T.tolist()),
        matlab.double(ez.T.tolist()),
        matlab.double(np.ones((1, len(pos))).tolist()),
        float(1),
        nargout=2,
    )
    got_basis, got_norm = _vsh_basis(pos, ex, ey, ez, 1, regular=True, origin=np.zeros(3))
    assert_allclose(got_basis, np.array(want_basis), rtol=1e-12, atol=1e-12)
    assert_allclose(got_norm, np.array(want_norm), rtol=1e-12, atol=1e-12)


def test_msss_external_debug_intermediate_parity(matlab_env):
    matlab, eng = matlab_env
    pos, ex_all, ey_all, ez_all, _ = _matlab_parity_geometry()
    r = pos[0]
    ex = ex_all[0]
    ey = ey_all[0]
    ez = ez_all[0]
    want = eng.debug_sout_vsh_response(
        matlab.double(np.zeros((3, 1)).tolist()),
        matlab.double(r[:, np.newaxis].tolist()),
        matlab.double(ex[:, np.newaxis].tolist()),
        matlab.double(ey[:, np.newaxis].tolist()),
        matlab.double(ez[:, np.newaxis].tolist()),
        float(1),
        float(-1),
        nargout=1,
    )
    got_r = np.zeros((3, _MAG_D.shape[1]), float)
    got_theta = np.zeros(_MAG_D.shape[1], float)
    got_phi = np.zeros(_MAG_D.shape[1], float)
    got_ws = np.zeros((3, _MAG_D.shape[1]), complex)
    got_w = np.zeros((3, _MAG_D.shape[1]), complex)
    for idx in range(_MAG_D.shape[1]):
        r_this = r + _MAG_D[0, idx] * ex + _MAG_D[1, idx] * ey
        radius = np.linalg.norm(r_this)
        theta = np.arccos(np.clip(r_this[2] / radius, -1.0, 1.0))
        phi = np.arctan2(r_this[1], r_this[0])
        ws = np.conjugate(_vsh_modified(theta, phi, 1, -1, regular=True))
        st = np.sin(theta)
        ct = np.cos(theta)
        sp = np.sin(phi)
        cp = np.cos(phi)
        w = np.array(
            [
                ws[0] * st * cp + ws[1] * ct * cp - ws[2] * sp,
                ws[0] * st * sp + ws[1] * ct * sp + ws[2] * cp,
                ws[0] * ct - ws[1] * st,
            ],
            complex,
        )
        got_r[:, idx] = r_this
        got_theta[idx] = theta
        got_phi[idx] = phi
        got_ws[:, idx] = ws
        got_w[:, idx] = w
    assert_allclose(got_r, np.array(want["r_this"]), rtol=1e-12, atol=1e-12)
    assert_allclose(got_theta, np.array(want["theta"]).ravel(), rtol=1e-12, atol=1e-12)
    assert_allclose(got_phi, np.array(want["phi"]).ravel(), rtol=1e-12, atol=1e-12)
    assert_allclose(got_ws, np.array(want["ws"]), rtol=1e-12, atol=1e-12)
    assert_allclose(got_w, np.array(want["W"]), rtol=1e-12, atol=1e-12)
    assert_allclose(
        complex(want["scaled_element"]),
        _vsh_basis(
            r[np.newaxis, :],
            ex[np.newaxis, :],
            ey[np.newaxis, :],
            ez[np.newaxis, :],
            1,
            regular=True,
            origin=np.zeros(3),
        )[0][0, 0],
        rtol=1e-12,
        atol=1e-12,
    )


def test_multi_sss_matlab_parity_operator(matlab_env):
    matlab, eng = matlab_env
    pos, ex, ey, ez, origins = _matlab_parity_geometry()
    want_in, want_out = eng.multi_sss(
        matlab.double(origins[0][np.newaxis, :].tolist()),
        matlab.double(origins[1][np.newaxis, :].tolist()),
        matlab.double(pos.T.tolist()),
        matlab.double(ex.T.tolist()),
        matlab.double(ey.T.tolist()),
        matlab.double(ez.T.tolist()),
        matlab.double(np.ones((1, len(pos))).tolist()),
        float(2),
        float(1),
        float(0.005),
        nargout=2,
    )
    info = mne.create_info([f"AA{i}[{axis}]" for i, axis in enumerate("XYZXYZ")], 1000.0, ch_types="mag")
    for idx, ch in enumerate(info["chs"]):
        ch["coil_type"] = FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2
        ch["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
        ch["loc"][:3] = pos[idx]
        ch["loc"][3:6] = ex[idx]
        ch["loc"][6:9] = ey[idx]
        ch["loc"][9:12] = ez[idx]
    model = _compute_msss_model(
        info,
        int_order=2,
        ext_order=1,
        origins=origins,
        threshold=0.005,
    )
    want_in = np.array(want_in)
    want_out = np.array(want_out)
    want_operator = np.concatenate(
        [want_in, np.zeros((len(pos), want_out.shape[1]))], axis=1
    ) @ pinv(np.concatenate([want_in, want_out], axis=1))
    assert model["snin"].shape[1] == want_in.shape[1]
    assert_allclose(model["projector"], want_operator, rtol=1e-8, atol=1e-8)
    rng = np.random.RandomState(0)
    u, _, _ = np.linalg.svd(want_operator, full_matrices=False)
    coeff = rng.standard_normal((want_in.shape[1], 4000))
    phi = u[:, : want_in.shape[1]] @ coeff
    got = model["projector"] @ phi
    want = want_operator @ phi
    ch_names = [f"AA{i}[Z]" for i in range(len(pos))]
    assert _raw_rank(got, ch_names) == _raw_rank(want, ch_names)
