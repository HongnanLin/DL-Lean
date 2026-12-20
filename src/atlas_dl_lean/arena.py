"""Compatibility import. Implementation lives in plugins.prompt_arena."""
import sys
from .plugins import prompt_arena as _implementation

sys.modules[__name__] = _implementation
