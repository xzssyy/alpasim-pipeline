"""Run the same CPU diagnostics as alpasim-pipeline check-env from a checkout."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from alpasim_pipeline.environment.check import main

    raise SystemExit(main())
