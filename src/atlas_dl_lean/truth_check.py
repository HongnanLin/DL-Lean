"""Compatibility import. Implementation lives in plugins.atlas_platform.truth_check."""
import sys
from .plugins.atlas_platform import truth_check as _implementation

sys.modules[__name__] = _implementation
