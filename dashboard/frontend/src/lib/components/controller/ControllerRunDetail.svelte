<script lang="ts">
	// The picked run: its state, times and every number its END (or gate) line recorded. Fields it lacks are not shown.
	import { createEventDispatcher } from 'svelte'
	import type { Experiment } from '$lib/types'
	import { runParams, runResults, runState } from '$lib/controller'
	import { formatEastern } from '$lib/dateFormat'

	export let run: Experiment
	export let endNote: string = ''

	const dispatch = createEventDispatcher<{ close: void }>()

	$: state = runState(run.status, runParams(run).kind)
	$: results = runResults(run)
	$: times = [
		{ label: 'START (ET)', value: formatEastern(run.started_at) },
		{ label: 'END (ET)', value: formatEastern(run.ended_at) },
	].filter((t) => t.value !== '-')
</script>

<button class="back" on:click={() => dispatch('close')}>&larr; All runs</button>

<div class="card">
	<div class="card-header">
		<span class="card-title">{run.name}</span>
		<span class="state {state.cls}">{state.label}</span>
	</div>
	{#if run.status_message}
		<p class="message">{run.status_message}</p>
	{/if}
	{#if runParams(run).what}
		<p class="message">{runParams(run).what}</p>
	{/if}
	<dl class="facts">
		{#each [...times, ...results] as f}
			<div>
				<dt>{f.label}</dt>
				<dd>{f.value}</dd>
			</div>
		{/each}
	</dl>
	{#if results.length === 0}
		<p class="message">No results recorded for this run yet.</p>
	{:else if endNote && runParams(run).kind !== 'gate'}
		<p class="note">Numbers: {endNote}</p>
	{/if}
</div>

<style>
	.back {
		margin-bottom: 1rem;
		padding: 0.35rem 0.8rem;
		border: 1px solid var(--glass-border-highlight);
		border-radius: 8px;
		background: var(--glass-input-bg);
		color: var(--accent-blue);
		font: inherit;
		font-size: 1rem;
		cursor: pointer;
	}

	.state { font-weight: 600; }
	.state.done { color: var(--accent-green); }
	.state.failed { color: var(--accent-red); }
	.state.void { color: var(--text-tertiary); }
	.state.flying { color: var(--accent-blue); }
	.state.waiting { color: var(--accent-yellow); }

	.message, .note {
		font-size: 1rem;
		color: var(--text-secondary);
		margin: 0 0 0.75rem 0;
	}

	.note { margin: 0.75rem 0 0 0; }

	.facts {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
		gap: 0.75rem;
		margin: 0;
	}

	dt {
		font-size: 1rem;
		color: var(--text-tertiary);
	}

	dd {
		font-size: 1rem;
		margin: 0;
		color: var(--text-primary);
	}
</style>
