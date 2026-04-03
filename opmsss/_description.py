# Authors: The OpenAI Codex agent and contributors.
# License: BSD-3-Clause

import json

import numpy as np

from mne.utils import _validate_type

_OPMSSS_TAG_PREFIX = "opmsss:"
_OPMSSS_META_VERSION = 1


def _to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_jsonable(val) for key, val in value.items()}
    return value


def _split_description(info):
    _validate_type(info, dict, "info")
    desc = str(info.get("description") or "")
    text_parts = []
    tag_parts = []
    for piece in desc.split("||"):
        piece = piece.strip()
        if not piece:
            continue
        if piece.startswith(_OPMSSS_TAG_PREFIX):
            tag_parts.append(piece)
        else:
            text_parts.append(piece)
    return text_parts, tag_parts


def _decode_tag(tag):
    payload = tag[len(_OPMSSS_TAG_PREFIX) :]
    try:
        meta = json.loads(payload)
    except Exception:
        return dict(method=str(payload))
    if isinstance(meta, dict):
        return meta
    return dict(method=str(payload))


def _get_opmsss_metadata(info):
    _, tag_parts = _split_description(info)
    return tuple(_decode_tag(tag) for tag in tag_parts)


def _get_opmsss_methods(info):
    methods = []
    for meta in _get_opmsss_metadata(info):
        method = meta.get("method")
        if method is not None:
            methods.append(str(method))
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


def _set_opmsss_metadata(info, method, **meta):
    _validate_type(info, dict, "info")
    method = str(method)
    text_parts, tag_parts = _split_description(info)
    tags = [_decode_tag(tag) for tag in tag_parts]
    tags = [tag for tag in tags if tag.get("method") != method]
    new_tag = dict(v=_OPMSSS_META_VERSION, method=method)
    new_tag.update({key: _to_jsonable(val) for key, val in meta.items()})
    tags.append(new_tag)
    encoded = [_OPMSSS_TAG_PREFIX + json.dumps(tag, sort_keys=True, separators=(",", ":")) for tag in tags]
    pieces = text_parts + encoded
    info["description"] = " || ".join(pieces) if pieces else None
    return new_tag


def _mark_opmsss_method(info, method):
    return _set_opmsss_metadata(info, method)

