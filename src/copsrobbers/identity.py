"""Stable serialization and independent deterministic random streams."""

import hashlib
import json


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(*values):
    return hashlib.sha256(json_text(values).encode("utf-8")).hexdigest()


def seed(master, stream, *key):
    return int(digest(master, stream, key)[:16], 16)
