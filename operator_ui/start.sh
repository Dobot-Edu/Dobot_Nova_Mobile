#!/usr/bin/env bash
set -euo pipefail
ui=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$ui/.." && pwd)
source "$root/config/runtime.env"
export NOVA_PYTHON="${NOVA_PYTHON:-$NOVA_BOARD_PYTHON}"
cd "$root"
exec /usr/bin/python3 -B -m operator_ui.desktop
