"""Cairn — grounded, permission-aware answers from your technical documents."""

import os as _os

__version__ = "0.1.0"

# Backward compatibility: accept legacy RAAS_* environment variables (pre-rename) as CAIRN_* equivalents.
for _k, _v in list(_os.environ.items()):
    if _k.startswith("RAAS_"):
        _os.environ.setdefault("CAIRN_" + _k[5:], _v)
