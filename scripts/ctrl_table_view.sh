#!/bin/bash
# The one controller table in a window that scrolls (Luiz 29/12/2026): no line wraps, the header and the arm names stay in place.
# Arrow keys scroll in every direction, R reads the newest table (the hourly tick writes it), q quits. Run it in a terminal of its own.
cd "$(dirname "$0")/.." || exit 2
F=${1:-logs/controller/tick/ctrl.txt}
[ -s "$F" ] || { echo "no table yet: $F" >&2; exit 1; }
export LESSCHARSET=utf-8 LESSUTFCHARDEF=
exec less -S --shift 24 --header 4,43 "$F"
