# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

from mne.utils import _validate_type

_OPMSSS_TAG_PREFIX = "opmsss:"


def _get_opmsss_methods(info):
    _validate_type(info, dict, "info")
    desc = str(info.get("description") or "")
    methods = []
    for piece in desc.split("||"):
        piece = piece.strip()
        if piece.startswith(_OPMSSS_TAG_PREFIX):
            methods.append(piece[len(_OPMSSS_TAG_PREFIX) :])
    return tuple(methods)


def _check_no_opmsss_method(info, method=None):
    methods = _get_opmsss_methods(info)
    if not methods:
        return
    if method is not None and method in methods:
        raise ValueError(f"{method} has already been applied to this raw object.")
    found = ", ".join(methods)
    raise ValueError(
        "This raw object already carries OPM-SSS processing metadata in "
        f"info['description']: {found}."
    )


def _mark_opmsss_method(info, method):
    _validate_type(info, dict, "info")
    method = str(method)
    methods = set(_get_opmsss_methods(info))
    if method in methods:
        return
    desc = str(info.get("description") or "").strip()
    tag = f"{_OPMSSS_TAG_PREFIX}{method}"
    info["description"] = f"{desc} ||{tag}" if desc else tag
