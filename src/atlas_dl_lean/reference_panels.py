"""Compatibility import. Implementation lives in plugins.reference_panels."""
import sys
from .plugins import reference_panels as _implementation

sys.modules[__name__] = _implementation
