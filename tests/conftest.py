"""Settings required before the inference modules are imported."""

import os

# The TypeSafe runner reads this name while the module is imported.
os.environ.setdefault("TYPESAFE_RATIO_QUEUE_LENGTH", "2")
