# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

"""Compare PSDs for raw, HFC, AMM, and itSSS on the sample OPM datasets.

Run from the repository root, for example:

    env HOME=/tmp PYTHONPATH=$PWD conda run --no-capture-output -n mne-hamilton \
        python examples/plot_opm_denoising_psd.py --save /tmp/opm_denoising_psd.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import mne
from mne.preprocessing.hfc import compute_proj_hfc

from opmsss import adaptive_multipole_model, iterated_signal_space_separation


ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    ROOT / "data" / "opm-noise_meg.fif",
    ROOT / "data" / "opm-noise-bads_meg.fif",
)
AMM_KWARGS = dict(int_order=2, ext_order=1)
ITSSS_KWARGS = dict(int_order=2, ext_order=1, n_iter=2, mode="matlab")
TEMPORAL_CORR_LIMIT = 0.98
HFC_ORDER = 2
FMIN = 1.0
FMAX = 120.0


def _load_meg_only(fname: Path, duration: float | None) -> mne.io.BaseRaw:
    raw = mne.io.read_raw_fif(fname, preload=False)
    meg_names = [raw.ch_names[p] for p in mne.pick_types(raw.info, meg=True, exclude=[])]
    raw.pick(meg_names)
    if duration is not None:
        raw.crop(0, min(duration, raw.times[-1]))
    raw.load_data()
    return raw


def _apply_hfc(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    raw_hfc = raw.copy()
    raw_hfc.add_proj(
        compute_proj_hfc(raw_hfc.info, order=HFC_ORDER, accuracy="point")
    )
    raw_hfc.apply_proj()
    return raw_hfc


def _apply_amm(raw: mne.io.BaseRaw, *, temporal: bool) -> mne.io.BaseRaw:
    raw_amm, _ = adaptive_multipole_model(
        raw.copy(),
        corr_limit=TEMPORAL_CORR_LIMIT if temporal else 1.0,
        interpolate_bads=bool(raw.info["bads"]),
        **AMM_KWARGS,
    )
    return raw_amm


def _apply_itsss(raw: mne.io.BaseRaw, *, temporal: bool) -> mne.io.BaseRaw:
    raw_sss, _ = iterated_signal_space_separation(
        raw.copy(),
        corr_limit=TEMPORAL_CORR_LIMIT if temporal else 1.0,
        interpolate_bads=bool(raw.info["bads"]),
        **ITSSS_KWARGS,
    )
    return raw_sss


def _mean_psd_db(raw: mne.io.BaseRaw) -> tuple[np.ndarray, np.ndarray]:
    n_fft = min(raw.n_times, int(round(raw.info["sfreq"] * 8)))
    spec = raw.compute_psd(
        method="welch",
        fmin=FMIN,
        fmax=FMAX,
        picks="meg",
        exclude=[],
        n_fft=max(n_fft, 256),
        verbose="error",
    )
    psd, freqs = spec.get_data(return_freqs=True)
    mean_psd = np.mean(psd, axis=0)
    mean_psd_db = 10 * np.log10(np.maximum(mean_psd, np.finfo(float).tiny))
    return freqs, mean_psd_db


def _make_panel(ax: plt.Axes, raw: mne.io.BaseRaw, title: str) -> None:
    variants = {
        "Raw": raw,
        f"HFC (order={HFC_ORDER})": _apply_hfc(raw),
        "AMM": _apply_amm(raw, temporal=False),
        f"AMM + CCA ({TEMPORAL_CORR_LIMIT:.2f})": _apply_amm(raw, temporal=True),
        "itSSS": _apply_itsss(raw, temporal=False),
        f"itSSS + tSSS ({TEMPORAL_CORR_LIMIT:.2f})": _apply_itsss(raw, temporal=True),
    }
    for label, inst in variants.items():
        freqs, mean_psd_db = _mean_psd_db(inst)
        ax.plot(freqs, mean_psd_db, label=label, linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean PSD (dB/Hz)")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(FMIN, FMAX)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Seconds to load from the start of each dataset (default: 30).",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional output path for the figure. If omitted, the figure is shown.",
    )
    args = parser.parse_args()

    raws = [_load_meg_only(fname, args.duration) for fname in DATASETS]
    fig, axes = plt.subplots(len(raws), 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, fname, raw in zip(axes, DATASETS, raws):
        title = fname.name
        if raw.info["bads"]:
            title += f" (marked bads: {', '.join(raw.info['bads'])})"
        _make_panel(ax, raw, title)
    axes[0].legend(loc="upper right", ncol=2)
    fig.suptitle(
        "OPM denoising PSD comparison\n"
        "itSSS temporal extension follows the effective MATLAB reference implementation"
    )

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=150)
        print(f"Saved figure to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
