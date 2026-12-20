"""Compatibility import. Implementation lives in plugins.qvhighlights."""
import sys
from .plugins import qvhighlights as _implementation

sys.modules[__name__] = _implementation
