"""Compatibility import. Implementation lives in plugins.atlas_platform.evidence."""
import sys
from .plugins.atlas_platform import evidence as _implementation

sys.modules[__name__] = _implementation
