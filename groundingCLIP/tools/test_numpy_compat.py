"""Run MMDetection evaluation with compatibility for the legacy LVIS API.

The lvis 0.5.3 evaluator still uses ``np.float``, which NumPy 1.24 removed.
This process-local alias changes no model, data, predictions, or metric logic;
it only restores the name expected by the upstream evaluator.
"""

import numpy as np

if "float" not in np.__dict__:
    np.float = float  # type: ignore[attr-defined]

from test import main


if __name__ == "__main__":
    main()
