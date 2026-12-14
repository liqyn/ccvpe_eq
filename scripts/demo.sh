#!/usr/bin/env bash
# Localizes five test panoramas with the released model and writes demo.png; no dataset needed.
set -euo pipefail
python -m ccvpe_eq.demo "$@"
