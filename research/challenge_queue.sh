#!/usr/bin/env bash
# Run the registered winner challenge after the main workflow releases the DGX.
set -euo pipefail
registration=artifacts/ordering-challenge-registration-v2/registration.json
data=artifacts/ordering-challenge-data-v2
runs=artifacts/ordering-challenge-runs-v2
main=artifacts/confirmatory-v1
exec 9>"$main/.training.lock"
flock -x 9

"${RSE_PYTHON:-python3}" - <<'PY'
import json
from pathlib import Path
from shutil import disk_usage
study = Path('artifacts/confirmatory-v1')
if not (study/'report/study-summary.json').is_file():
    raise SystemExit('main confirmatory scoring and reporting did not complete')
if len(list((study/'secondary'/'ordinary').glob('*-630.json'))) != 36:
    raise SystemExit('main ordinary-language factual and shortcut scoring did not complete')
r = json.loads(Path('artifacts/ordering-challenge-registration-v2/registration.json').read_text())
if disk_usage(study).free < r['run_protocol']['estimated_checkpoint_bytes'] + 3 * 1024**3:
    raise SystemExit('insufficient storage for the locked challenge and scoring outputs')
PY
"${RSE_PYTHON:-python3}" -m research.challenge_workflow train --data "$data" --registration "$registration" --runs "$runs"
"${RSE_PYTHON:-python3}" -m research.challenge_evaluation --data "$data" --registration "$registration" --runs "$runs" --output artifacts/ordering-challenge-evaluation-v2
