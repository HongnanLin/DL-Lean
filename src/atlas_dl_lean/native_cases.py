"""Compatibility import. Implementation lives in engines.l1_replay."""
import sys
from .engines import l1_replay as _implementation

sys.modules[__name__] = _implementation
