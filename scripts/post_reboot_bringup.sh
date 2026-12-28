#!/usr/bin/env bash
# POST-REBOOT BRING-UP (written 14/09/2026 for the macOS 27 update reboot).
#
# A reboot kills EVERY detached (PPID=1) process: dashboard, IDS worker, memory
# sampler + watchdog, vite, the controller chains and the run they were flying.
# This script relaunches all but the controller queue (step 5), in dependency
# order, each idempotent (skips what is already up), each detached so it survives
# this shell. Run it ONCE after login, from a terminal:
#
#     bash scripts/post_reboot_bringup.sh
#
# DETACH (19/09/2026): every launch goes through scripts/detach_launch.py, which
# calls setsid(2) so the child gets its OWN session and is reparented to launchd
# (PPID=1). The previous `nohup … & disown` only ignored SIGHUP: the children stayed
# in the launching shell's process group, and when that shell was a Claude Code
# Bash call, the CLI restart at 11:13 EDT 19/09 reaped dashboard, worker, sampler,
# watchdog and vite in one go (see feedback_detach_background_processes).
# `nohup`/`disown` are NOT enough on macOS, which ships no setsid(1).
#
# What it deliberately does NOT do:
#   - re-arm the Claude tick cron (session-only — CronCreate from
#     docs/controller_status_tick_prompt.md in the CLI session)
#   - arm the controller queue (step 5 only says whether a run is flying)
#   - touch the IDS DB: the worker's own find_stale_running_flows requeues the
#     flow that was running at the reboot (stale flows REQUEUE, never fail).
set -u
PROJ="/Users/lacg/wnn"
VOL="/Volumes/20260401-WDBlack-SN850X-2TB"
PY="$VOL/wnn/venv/bin/python"
DASH="$VOL/cargo-target-dash-r1100/release/wnn-dashboard"     # live binary since 13/12/2026; NEVER dashboard/target (03/07) or cargo-target (04/12)
cd "$PROJ" || exit 1
unset CONDA_PREFIX || true
export PYTHONPATH="$PROJ/src/wnn:"
log() { echo "[bringup $(date -u +%FT%TZ)] $*"; }
# detach <logfile> <cwd> -- <command…>  → prints the detached PID (PPID=1)
detach() { python3 "$PROJ/scripts/detach_launch.py" "$@"; }

# ---- preconditions ---------------------------------------------------------
[ -f "$VOL/wnn/db/wnn.db" ] || { log "ABORT: $VOL not mounted (DB missing)"; exit 1; }
[ -x "$DASH" ] || { log "ABORT: dashboard binary missing at $DASH"; exit 1; }
"$PY" -c "import ram_controller as c, ram_accelerator as a; print('wheels ok controller ABI', c.ABI_VERSION, 'worker ABI', a.ABI_VERSION)" || { log "ABORT: wheels do not import"; exit 1; }

up() { pgrep -f "$1" >/dev/null 2>&1; }   # caller brackets the pattern's last char

# ---- 1. dashboard (cwd dashboard/, CARGO_TARGET_DIR, log dashboard.out) -----
if up "release/wnn-dashboar[d]"; then log "dashboard already up"; else
	pid=$(detach "$PROJ/dashboard.out" "$PROJ/dashboard" -- "$DASH")
	for i in $(seq 1 30); do curl -sk -o /dev/null https://localhost:3000/api/flows && break; sleep 1; done
	log "dashboard launched (pid $pid, ppid $(ps -o ppid= -p "$pid" | tr -d ' '))"
fi

# ---- 2. IDS worker (rayon 13, log logs/ids/worker.log on the WD drive) ---------------
if up "wnn.ram.experiments.worke[r]"; then log "worker already up"; else
	pid=$(RAYON_NUM_THREADS=13 WNN_EVAL_IN_PLACE=1 detach "$VOL/wnn/logs/ids/worker.log" "$PROJ" -- \
		"$PY" -u -B -m wnn.ram.experiments.worker --url https://localhost:3000 --no-ssl-verify)
	log "worker launched (pid $pid, ppid $(ps -o ppid= -p "$pid" | tr -d ' ')) — it requeues the flow that was running at the reboot"
fi

# ---- 3. memory sampler + watchdog -------------------------------------------
if up "controller_mem_sample[r].sh"; then log "mem sampler already up"; else
	pid=$(detach /dev/null "$PROJ" -- bash scripts/controller_mem_sampler.sh); log "mem sampler launched (pid $pid)"
fi
if up "controller_mem_watchdo[g].sh"; then log "mem watchdog already up"; else
	pid=$(detach "$PROJ/logs/controller/mem_watchdog.log" "$PROJ" -- bash scripts/controller_mem_watchdog.sh); log "mem watchdog launched (pid $pid)"
fi

# ---- 4. vite dev server (:5173) ---------------------------------------------
if up "node_modules/.bin/vit[e] dev"; then log "vite already up"; else
	pid=$(detach "$PROJ/logs/vite.log" "$PROJ/dashboard/frontend" -- npm run dev)
	log "vite launched (pid $pid)"
fi

# ---- 5. controller queue: by hand (20/12/2026) --------------------------------
# The September arm-B chain and marker-repair steps are gone (finished programmes). The live queue is an experiment
# spec: re-arm it with logs/controller/queue/run_spec_after.sh, command in .claude/context-snapshot.md.
pgrep -f "wnn.control.phased_g[a]" >/dev/null && log "a controller is flying" || log "no controller flying: arm the next spec by hand"

log "DONE. Remaining by hand: (1) re-arm the tick cron in the Claude session from docs/controller_status_tick_prompt.md;"
log "      (2) verify PPID=1 on everything: ps -o pid,ppid,command -ax | grep -E 'wnn-dashboard|experiments.worker|mem_(sampler|watchdog)|vite dev' | grep -v grep"
log "      (3) IDS: sqlite3 'file:$VOL/wnn/db/wnn.db?mode=ro' \"select id,name,status from flows where status in ('running','queued') order by id limit 3;\" — the reboot-interrupted flow should be back to queued/running, never failed."
