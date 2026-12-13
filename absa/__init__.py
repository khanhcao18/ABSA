"""Vietnamese ABSA; shared packages live together here, retaining their historic import names."""

import sys
from pathlib import Path

# Preserve training/transformer_absa/experiment01 module identities used by saved runs.
_shared = str(Path(__file__).resolve().parent)
if _shared not in sys.path:
    sys.path.append(_shared)
