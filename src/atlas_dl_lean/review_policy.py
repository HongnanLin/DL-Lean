"""Compatibility import. Implementation lives in plugins.atlas_platform.review_policy."""
import sys
from .plugins.atlas_platform import review_policy as _implementation

sys.modules[__name__] = _implementation
