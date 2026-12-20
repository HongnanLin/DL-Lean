"""Compatibility import. Implementation lives in plugins.atlas_platform.field_metrics."""
import sys
from .plugins.atlas_platform import field_metrics as _implementation

sys.modules[__name__] = _implementation
