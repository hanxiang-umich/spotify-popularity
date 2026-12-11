"""Run the full pipeline: data audit + EDA, models, figures.

Usage:  python run_all.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import eda      # noqa: E402
import models   # noqa: E402  (models.main() also redraws Fig. 2-4)

if __name__ == "__main__":
    print("== Step 1/2: data audit, EDA and tests ==")
    eda.main()
    print("== Step 2/2: models, interpretation and figures ==")
    models.main()
    print("Done. See results/ and figures/.")
