"""Compatibility import. Implementation lives in plugins.atlas_platform.review_events."""
import sys
from .plugins.atlas_platform import review_events as _implementation

sys.modules[__name__] = _implementation
