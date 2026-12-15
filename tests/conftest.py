"""Settings required before the inference modules are imported."""

import os

# The TypeSafe runner reads this name while the module is imported.
os.environ.setdefault("RATIO_QUEUE_LENGTH", "2")
