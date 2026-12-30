#!/bin/bash
# THE way to show Luiz a result table (30/12/2026): the usual tables, in the agreed colours, as terminal text inside the reply. It prints one code block per table set; put that block in the reply
# exactly as printed. The mod tools/claude-mods/result-tables (installed in ~/.claude/skills) draws the table there. Layout and colours are fixed: .claude/agents/result-tables.md.
#   scripts/show_tables.sh ctrl     the two controller tables on the ordinary day, against MPCOF tuned
#   scripts/show_tables.sh ids      the IDS tables, each against its best classical row
#   scripts/show_tables.sh          both
#   --picture                       PNG files instead, to send with SendUserFile: only when Luiz asks for a picture (on the iPad the mod does not draw)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
D=/Users/lacg/wnn/logs/controller/tick rc=0 WHAT=both PIC=
for a in "$@"; do case $a in ctrl|ids|both) WHAT=$a ;; --picture) PIC=1 ;; *) echo "ctrl, ids, --picture or nothing" >&2; exit 2 ;; esac; done
draw() {   # NAME COMMAND...
	local n=$1 f; shift
	if [ -n "$PIC" ]; then "$@" --png "$D/${n}_colour.png" && echo "SEND $D/${n}_colour.png" && return
	else f=$("$@" --shown "$D/shown") && printf '```result-table\n%s\n```\n' "$f" && return; fi
	echo "!! TABLE FAILED: $n"; rc=1
}
[ "$WHAT" = ids ] || draw ctrl scripts/ctrl_usual_tables.sh
[ "$WHAT" = ctrl ] || draw ids scripts/ids_colour_tables.py
exit $rc
