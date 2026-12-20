"""Compatibility import. Implementation lives in engines.l1_optimizer."""
import sys
from .engines import l1_optimizer as _implementation

sys.modules[__name__] = _implementation
