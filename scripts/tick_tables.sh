#!/usr/bin/env bash
# Hourly tick tables (Luiz 05/12 "tables only when changed", 15/12 tick slimming).
# Runs each tick table, keeps the previous copy in logs/controller/tick/, and prints
# a line per table ONLY when it changed, then the code block of scripts/show_tables.sh: put in the reply as it is, the terminal draws the coloured table there (30/12/2026).
# The plain text stays in logs/controller/tick/<name>.txt. Unchanged → one line per run.
# Durable copies (logs/ is on the WD volume, untracked) survive /clear and restarts.
set -u
cd /Users/lacg/wnn || exit 1
DIR=logs/controller/tick
mkdir -p "$DIR"
DB="file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
NOW=$(TZ=America/New_York date "+%H:%M")
LAST=$(cat "$DIR/last_tick_utc" 2>/dev/null || echo "1970-01-01T00:00:00")
CHANGED=""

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
		echo "$name changed"
		mv "$new" "$old"; date "+%H:%M" > "$DIR/$name.since"
		CHANGED="$CHANGED $name"
	fi
}

# The two usual controller tables (all-in hold, figure-8) with the ordinary day's reads (Luiz 30/12: the tables we had, one record on one line, no new table without his yes).
# On demand only: the one merged table on the ordinary day (Luiz 29/12; the old conditions: scripts/ctrl_one_table.sh --old-conditions); every column of the old two tables: scripts/ctrl_tick_table.sh --pos-sensor mocap
# Printed whole when it changed (Luiz 29/12); scripts/ctrl_table_view.sh shows the same file without wrapped lines
emit ctrl '' scripts/ctrl_usual_tables.sh
emit ids 's/flying [0-9.]+h/flying/' python3 scripts/ids_width_tick_table.py
# cicids / ciciot hosts + IDS-97 arms (the width table above is unswr only)
emit ids95 '' python3 scripts/ids95_tick_table.py

# unswt table only when an unswt flow is live or finished since the last tick
UNSWT=$(sqlite3 "$DB" "select count(*) from flows where name like '%-unswt-%' and status != 'cancelled' and (status in ('running','queued') or completed_at > '$LAST');")
[ "${UNSWT:-0}" -gt 0 ] && emit unswt '' python3 scripts/ids_unswt_tick_table.py

case "$CHANGED " in *" ctrl "*) scripts/show_tables.sh ctrl ;; esac
case "$CHANGED " in *" ids "*|*" ids95 "*|*" unswt "*) scripts/show_tables.sh ids ;; esac
# newest stamp by file time, not by HH:MM text (that breaks across midnight)
[ -z "$CHANGED" ] && echo "tables unchanged since $(cat "$(ls -t "$DIR"/*.since | head -1)")"
date -u "+%Y-%m-%dT%H:%M:%S" > "$DIR/last_tick_utc"
