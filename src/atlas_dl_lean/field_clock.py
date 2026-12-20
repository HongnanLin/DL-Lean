"""Compatibility import. Implementation lives in plugins.atlas_platform.field_clock."""
import sys
from .plugins.atlas_platform import field_clock as _implementation

sys.modules[__name__] = _implementation
