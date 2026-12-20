"""Compatibility import. Implementation lives in plugins.atlas_platform.statements."""
import sys
from .plugins.atlas_platform import statements as _implementation

sys.modules[__name__] = _implementation
