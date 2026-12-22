<script lang="ts">
	// One (arm, seed) cell of the queue grid: the current attempt's state and,
	// when done, its END stable % / err ° and wall minutes.
	import { createEventDispatcher } from 'svelte'
	import type { Experiment } from '$lib/types'
	import { fmtNum, runMetrics, runParams, runState } from '$lib/controller'

	/** All attempts of this (arm, seed), queue order; the last one is shown. */
	export let attempts: Experiment[] = []
	export let selectedId: number | null = null

	const dispatch = createEventDispatcher<{ select: number }>()

	$: run = attempts.length > 0 ? attempts[attempts.length - 1] : null
	$: state = run ? runState(run.status, runParams(run).kind) : { label: 'not queued', cls: 'none' }
	$: m = run ? runMetrics(run) : {}
	$: scored = Number.isFinite(m.stable) || Number.isFinite(m.err)
	$: selected = run !== null && run.id === selectedId
</script>

{#if run}
	<button
		class="cell {state.cls}"
		class:selected
		title={run.status_message || runParams(run).tag || run.name}
		on:click={() => run && dispatch('select', run.id)}
	>
		<span class="state">{state.label}</span>
		{#if run.status === 'completed' && scored}
			<span class="metric">{fmtNum(m.stable, 1)} % · {fmtNum(m.err, 3)} °</span>
		{/if}
		{#if m.wall_min !== null && m.wall_min !== undefined}
			<span class="wall">{fmtNum(m.wall_min, 0)} min</span>
		{/if}
		{#if attempts.length > 1}
			<span class="attempts">{attempts.length} attempts</span>
		{/if}
	</button>
{:else}
	<div class="cell none"><span class="state">{state.label}</span></div>
{/if}

<style>
	.cell {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: 0.1rem;
		width: 100%;
		padding: 0.4rem 0.6rem;
		border-radius: 8px;
		border: 1px solid var(--glass-border);
		background: var(--glass-input-bg);
		color: var(--text-primary);
		font: inherit;
		font-size: 1rem;
		text-align: left;
		cursor: pointer;
	}

	div.cell {
		cursor: default;
	}

	.cell.selected {
		border-color: var(--accent-blue);
		box-shadow: 0 0 0 1px var(--accent-blue);
	}

	.state {
		font-weight: 600;
	}

	.done .state { color: var(--accent-green); }
	.failed .state { color: var(--accent-red); }
	.void .state { color: var(--text-tertiary); }
	.flying .state { color: var(--accent-blue); }
	.waiting .state { color: var(--accent-yellow); }
	.none .state { color: var(--text-tertiary); font-weight: 400; }

	.metric {
		font-family: 'JetBrains Mono', monospace;
	}

	.wall, .attempts {
		color: var(--text-secondary);
	}
</style>
