"""Compatibility import. Implementation lives in core.documents."""
import sys
from .core import documents as _implementation

sys.modules[__name__] = _implementation
