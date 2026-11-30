"""Shared pytest setup.

`cag_gateway.main` builds a module-level `app = create_app()` at import time, which creates
data/snapshot directories. Point them at a throwaway temp dir so tests never touch the repo tree.
"""

from __future__ import annotations

import os
import tempfile

_TMP_ROOT = tempfile.mkdtemp(prefix="cag-test-")
os.environ.setdefault("CAG_DATA_DIR", os.path.join(_TMP_ROOT, "data"))
os.environ.setdefault("CAG_SNAPSHOT_DIR", os.path.join(_TMP_ROOT, "snapshots"))
