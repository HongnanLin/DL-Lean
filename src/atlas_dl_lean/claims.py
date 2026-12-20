"""Compatibility import. Implementation lives in plugins.atlas_platform.claims."""
import sys
from .plugins.atlas_platform import claims as _implementation

sys.modules[__name__] = _implementation
