"""Compatibility import. Implementation lives in plugins.atlas_platform.notices."""
import sys
from .plugins.atlas_platform import notices as _implementation

sys.modules[__name__] = _implementation
