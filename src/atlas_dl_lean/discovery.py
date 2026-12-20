"""Compatibility import. Implementation lives in engines.discovery."""
import sys
from .engines import discovery as _implementation

sys.modules[__name__] = _implementation
