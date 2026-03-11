# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mne.forward.forward import Forward
from mne.utils import _validate_type


@dataclass(frozen=True)
class OPMSSSProjector:
    """Native projector object for AMM / itSSS / mSSS."""

    method: str
    operator: np.ndarray
    ch_names: tuple[str, ...]
    params: dict = field(default_factory=dict)
    version: int = 1

    def __post_init__(self):
        method = str(self.method)
        if method not in ("amm", "itsss", "msss"):
            raise ValueError(f"Unsupported OPMSSSProjector method {method!r}.")
        operator = np.asarray(self.operator, float)
        ch_names = tuple(str(name) for name in self.ch_names)
        if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
            raise ValueError("operator must be a square 2D array.")
        if operator.shape[0] != len(ch_names):
            raise ValueError(
                "operator shape does not match the number of channel names "
                f"({operator.shape[0]} != {len(ch_names)})."
            )
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "ch_names", ch_names)
        object.__setattr__(self, "params", _jsonify(self.params))

    def reordered(self, ch_names):
        ch_names = tuple(str(name) for name in ch_names)
        if ch_names == self.ch_names:
            return self.operator
        name_to_idx = {name: idx for idx, name in enumerate(self.ch_names)}
        try:
            order = [name_to_idx[name] for name in ch_names]
        except KeyError as exc:
            raise ValueError(
                f"Channel {exc.args[0]!r} missing from {self.method} projector."
            ) from exc
        return self.operator[np.ix_(order, order)]

    def __eq__(self, other):
        if not isinstance(other, OPMSSSProjector):
            return NotImplemented
        return (
            self.method == other.method
            and self.version == other.version
            and self.ch_names == other.ch_names
            and self.params == other.params
            and np.array_equal(self.operator, other.operator)
        )

    def apply_to_forward(self, forward, *, copy=True):
        """Premultiply a forward model by this projector."""
        _validate_type(forward, Forward, "forward")
        fwd = forward.copy() if copy else forward
        operator = self.reordered(fwd["sol"]["row_names"])
        fwd["sol"]["data"] = operator @ fwd["sol"]["data"]
        fwd["_orig_sol"] = operator @ fwd["_orig_sol"]
        if fwd["sol_grad"] is not None:
            fwd["sol_grad"]["data"] = operator @ fwd["sol_grad"]["data"]
            fwd["_orig_sol_grad"] = operator @ fwd["_orig_sol_grad"]
        return fwd

    def save(self, fname):
        """Save the projector to a standalone file."""
        fname = Path(fname)
        payload = dict(
            version=np.array(self.version, int),
            method=np.array(self.method),
            operator=self.operator,
            ch_names=np.array(self.ch_names, dtype=object),
            params_json=np.array(json.dumps(self.params, sort_keys=True)),
        )
        with fname.open("wb") as fid:
            np.savez_compressed(fid, **payload)

    @classmethod
    def load(cls, fname):
        """Load a projector from a standalone file."""
        fname = Path(fname)
        with fname.open("rb") as fid, np.load(fid, allow_pickle=True) as payload:
            version = int(payload["version"])
            if version != 1:
                raise ValueError(f"Unsupported OPMSSSProjector version {version}.")
            method = str(payload["method"].item())
            operator = np.array(payload["operator"], float)
            ch_names = tuple(str(name) for name in payload["ch_names"].tolist())
            params = json.loads(str(payload["params_json"].item()))
        return cls(
            method=method,
            operator=operator,
            ch_names=ch_names,
            params=params,
            version=version,
        )


def read_opmsss_projector(fname):
    """Read a saved OPMSSSProjector from disk."""
    return OPMSSSProjector.load(fname)


def _jsonify(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonify(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(val) for val in value]
    return value


__all__ = ("OPMSSSProjector", "read_opmsss_projector")
