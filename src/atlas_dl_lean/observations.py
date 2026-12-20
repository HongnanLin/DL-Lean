"""Compatibility import. Implementation lives in core.observations."""
import sys
from .core import observations as _implementation

sys.modules[__name__] = _implementation
