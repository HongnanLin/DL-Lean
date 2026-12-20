"""Compatibility import. Implementation lives in plugins.atlas_platform.field_protocol."""
import sys
from .plugins.atlas_platform import field_protocol as _implementation

sys.modules[__name__] = _implementation
