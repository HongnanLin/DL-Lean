"""Compatibility import. Implementation lives in plugins.atlas_platform.history."""
import sys
from .plugins.atlas_platform import history as _implementation

sys.modules[__name__] = _implementation
