"""Compatibility import. Implementation lives in engines.l2_single."""
import sys
from .engines import l2_single as _implementation

sys.modules[__name__] = _implementation
