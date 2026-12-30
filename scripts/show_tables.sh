#!/bin/bash
# THE way to show Luiz a result table (30/12/2026): draws the usual tables in colour and prints the picture's path; send that file with SendUserFile.
# Layout and colours are fixed: .claude/agents/result-tables.md. Never paste the plain text instead: a chat reply shows no colours.
#   scripts/show_tables.sh ctrl     the two controller tables on the ordinary day, against MPCOF tuned
#   scripts/show_tables.sh ids      the three IDS tables, each against its best classical row
#   scripts/show_tables.sh          both
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
D=/Users/lacg/wnn/logs/controller/tick; rc=0
case ${1:-both} in ctrl|ids|both) ;; *) echo "ctrl, ids or nothing" >&2; exit 2 ;; esac
draw() {   # NAME COMMAND...: the picture, or a loud failure
	local f=$D/$1_colour.png; shift
	if "$@" --png "$f"; then echo "SEND $f"; else echo "!! TABLE PICTURE FAILED: $f is the old one, do not send it"; rc=1; fi
}
[ "${1:-both}" = ids ] || draw ctrl scripts/ctrl_usual_tables.sh
[ "${1:-both}" = ctrl ] || draw ids scripts/ids_colour_tables.py
exit $rc
