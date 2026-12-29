#!/usr/bin/env bash
# PreCompact hook (Luiz 29/12/2026): its text becomes the instructions of the compaction summary. No machine state here: compact-state.sh reads that afterwards.
cat <<'T'
This session steers long experiments, so the summary must let the work go on without asking Luiz again. Keep, word for word where it is short:
1. Luiz's rulings of this session (adopted / not adopted / approved / refused), with the story number and the time, and every limit Luiz set.
   Also what Luiz took back: the later word counts. Never turn my own suggestion into Luiz's decision; name it as a suggestion.
2. Questions still open to Luiz, and what I recommended.
3. The hourly tick prompt, verbatim, and when the next tick fires.
4. Agents still running: id, task, what they must deliver, and what I do with it. Background waiters and what they wait for.
5. The queue: which launcher waits for which, by story number and seed, and what comes next.
6. Results since the last commit that are in no document yet, TEST only, with n and the seed. Never a VAL number.
7. Corrections: anything I told Luiz that turned out wrong.
8. Story numbers with their Plane ids, the files, branches and worktrees in use, and errors with their fix.
Leave out what the repository, CLAUDE.md, the memory files or the Plane stories already say: name the place instead.
T
