"""Compatibility import. Implementation lives in engines.l1_l2."""
import sys
from .engines import l1_l2 as _implementation

sys.modules[__name__] = _implementation
