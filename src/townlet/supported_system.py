"""Where Hamlet runs. An entry point reads this before the imports that fail elsewhere.

Training, serving and evaluation rely on Linux file locks, folder handles and extended attributes.
``python -m townlet.universe`` needs none of them. Keep this module free of imports beyond ``sys``.
"""

import sys

SUPPORTED = sys.platform == "linux"
_NAMES = {"win32": "Windows", "darwin": "macOS"}
_SYSTEM = sys.platform
if _SYSTEM in _NAMES:
    _SYSTEM = _NAMES[_SYSTEM]
UNSUPPORTED_SYSTEM = (
    "Hamlet needs Linux for training, evaluation and the live server. "
    f"This system is {_SYSTEM}.\n"
    "You can still check a pack here: python -m townlet.universe validate path/to/pack"
)
