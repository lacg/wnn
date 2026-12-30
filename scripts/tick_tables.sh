#!/usr/bin/env bash
# Hourly tick tables (Luiz 05/12 "tables only when changed", 15/12 tick slimming).
# Runs each tick table, keeps the previous copy in logs/controller/tick/, and prints
# a table ONLY when it changed (fenced, verbatim). Unchanged → one line per run.
# Durable copies (logs/ is on the WD volume, untracked) survive /clear and restarts.
set -u
cd /Users/lacg/wnn || exit 1
DIR=logs/controller/tick
mkdir -p "$DIR"
DB="file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
NOW=$(TZ=America/New_York date "+%H:%M")
LAST=$(cat "$DIR/last_tick_utc" 2>/dev/null || echo "1970-01-01T00:00:00")
CHANGED=0

# $1 name, $2 normaliser (sed expr; '' = none), rest = command
emit()
{
	local name=$1 norm=$2; shift 2
	local new="$DIR/$name.new" old="$DIR/$name.txt"
	"$@" > "$new" 2>&1
	if [ -f "$old" ] && diff -q <(sed -E "${norm:-s/^//}" "$old") <(sed -E "${norm:-s/^//}" "$new") >/dev/null
	then
		rm -f "$new"
	else
		printf '%s (changed):\n```\n' "$name"; cat "$new"; printf '```\n'
		mv "$new" "$old"; date "+%H:%M" > "$DIR/$name.since"
		CHANGED=1
	fi
}

# The two usual controller tables (all-in hold, figure-8) with the ordinary day's reads (Luiz 30/12: the tables we had, one record on one line, no new table without his yes).
# On demand only: the one merged table on the ordinary day (Luiz 29/12; the old conditions: scripts/ctrl_one_table.sh --old-conditions); every column of the old two tables: scripts/ctrl_tick_table.sh --pos-sensor mocap
# Printed whole when it changed (Luiz 29/12); scripts/ctrl_table_view.sh shows the same file without wrapped lines
emit ctrl '' scripts/ctrl_usual_tables.sh
scripts/ctrl_usual_tables.sh --html "$PWD/logs/controller/tick/ctrl_colour.html"   # the coloured page to send when the table changed
scripts/ids_colour_tables.py --html "$PWD/logs/controller/tick/ids_colour.html"
emit ids 's/flying [0-9.]+h/flying/' python3 scripts/ids_width_tick_table.py
# cicids / ciciot hosts + IDS-97 arms (the width table above is unswr only)
emit ids95 '' python3 scripts/ids95_tick_table.py

# unswt table only when an unswt flow is live or finished since the last tick
UNSWT=$(sqlite3 "$DB" "select count(*) from flows where name like '%-unswt-%' and status != 'cancelled' and (status in ('running','queued') or completed_at > '$LAST');")
[ "${UNSWT:-0}" -gt 0 ] && emit unswt '' python3 scripts/ids_unswt_tick_table.py

# newest stamp by file time, not by HH:MM text (that breaks across midnight)
[ "$CHANGED" -eq 0 ] && echo "tables unchanged since $(cat "$(ls -t "$DIR"/*.since | head -1)")"
date -u "+%Y-%m-%dT%H:%M:%S" > "$DIR/last_tick_utc"
