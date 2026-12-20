"""Compatibility import. Implementation lives in engines.l2_paired."""
import sys
from .engines import l2_paired as _implementation

sys.modules[__name__] = _implementation
