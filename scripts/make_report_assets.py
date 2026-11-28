"""Build every final table and figure into results/report_assets/ (PID Section 12).

Same as `python -m lowlight.cli report-assets`. Run it after copying the results from Colab
into the local `results/` folder:

    python scripts/make_report_assets.py
"""

from __future__ import annotations

import sys

from lowlight.cli import main

if __name__ == "__main__":
    sys.exit(main(["report-assets", *sys.argv[1:]]))
