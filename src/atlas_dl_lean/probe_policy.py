"""Compatibility import. Implementation lives in plugins.atlas_platform.probe_policy."""
import sys
from .plugins.atlas_platform import probe_policy as _implementation

sys.modules[__name__] = _implementation
