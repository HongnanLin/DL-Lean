"""Compatibility import. Implementation lives in plugins.atlas_platform.field_eval."""
import sys
from .plugins.atlas_platform import field_eval as _implementation

sys.modules[__name__] = _implementation
