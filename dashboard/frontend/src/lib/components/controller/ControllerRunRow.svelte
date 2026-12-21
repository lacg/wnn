<script lang="ts">
	// One run row: identity, times (Eastern), cost and the END numbers.
	import { createEventDispatcher } from 'svelte'
	import type { Experiment } from '$lib/types'
	import { fmtNum, runMetrics, runParams, runState } from '$lib/controller'
	import { formatEastern } from '$lib/dateFormat'

	export let run: Experiment
	export let selected: boolean = false

	const dispatch = createEventDispatcher<{ select: number }>()

	$: m = runMetrics(run)
	$: state = runState(run.status, runParams(run).kind)
	$: fails = m.stable_fail === null || m.stable_fail === undefined
		? '-'
		: `${m.stable_fail}/${m.n_eps ?? '?'}`
	$: tag = runParams(run).tag
</script>

<tr class:selected>
	<td class="name">
		<button class="select" title={tag ?? ''} on:click={() => dispatch('select', run.id)}>{run.name}</button>
	</td>
	<td class="state {state.cls}" title={run.status_message ?? ''}>{state.label}</td>
	<td>{formatEastern(run.started_at)}</td>
	<td>{formatEastern(run.ended_at)}</td>
	<td class="num">{fmtNum(m.wall_min, 0)}</td>
	<td class="num">{fmtNum(m.maxrss_gb, 1)}</td>
	<td class="genome">{m.genome ?? '-'}</td>
	<td class="num end">{fmtNum(m.stable, 1)}</td>
	<td class="num end">{fmtNum(m.err, 3)}</td>
	<td class="num end">{fmtNum(m.steady, 3)}</td>
	<td class="num end">{fmtNum(m.alt, 3)}</td>
	<td class="num end">{fmtNum(m.pos, 3)}</td>
	<td class="num end">{fmtNum(m.pos_hold, 3)}</td>
	<td class="num end">{fmtNum(m.dz_hold, 3)}</td>
	<td class="num end">{fails}</td>
</tr>

<style>
	td {
		font-size: 1rem;
		padding: 0.3rem 0.6rem;
		white-space: nowrap;
	}

	.select {
		background: none;
		border: none;
		padding: 0;
		font: inherit;
		font-size: 1rem;
		color: var(--accent-blue);
		cursor: pointer;
		text-align: left;
	}

	tr.selected td {
		background: rgba(59, 130, 246, 0.12);
	}

	.num {
		text-align: right;
	}

	.end {
		background: rgba(148, 163, 184, 0.05);
	}

	.state.done { color: var(--accent-green); }
	.state.failed { color: var(--accent-red); }
	.state.void { color: var(--text-tertiary); }
	.state.flying { color: var(--accent-blue); }
	.state.waiting { color: var(--accent-yellow); }
</style>
