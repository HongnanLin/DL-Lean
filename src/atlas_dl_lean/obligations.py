"""Compatibility import. Implementation lives in plugins.atlas_platform.obligations."""
import sys
from .plugins.atlas_platform import obligations as _implementation

sys.modules[__name__] = _implementation
