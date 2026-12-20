"""Compatibility import. Implementation lives in plugins.atlas_platform.inventory."""
import sys
from .plugins.atlas_platform import inventory as _implementation

sys.modules[__name__] = _implementation
