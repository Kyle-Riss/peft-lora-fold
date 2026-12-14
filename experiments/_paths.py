"""Where the experiment scripts read and write.

    PLF_WORK     working directory for bundles, dumps and figures (default: experiments/out)
    PLF_ARCHIVE  archived checkpoints and bundles (default: PLF_WORK)
    OPENPI_REPO  training repository whose ``src/`` provides openpi (default: ../goal-token-vla)
"""
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = pathlib.Path(os.environ.get("PLF_WORK", HERE / "out"))
ARCHIVE = pathlib.Path(os.environ.get("PLF_ARCHIVE", WORK))
OPENPI = pathlib.Path(os.environ.get("OPENPI_REPO", HERE.parents[1] / "goal-token-vla"))
SUPP = HERE / "supplementary"
LEDGER = HERE / "ledger" / "numbers_ledger.json"
for p in (str(OPENPI / "src"), str(SUPP), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
