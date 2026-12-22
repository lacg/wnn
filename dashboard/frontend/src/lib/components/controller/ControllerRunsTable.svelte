<script lang="ts">
	// All runs of the flow in queue order. The END numbers are the in-run
	// figure labelled by the spec's end_note — never "the read".
	import { createEventDispatcher } from 'svelte'
	import type { Experiment } from '$lib/types'
	import { stateSummary } from '$lib/controller'
	import CollapsibleCard from './CollapsibleCard.svelte'
	import ControllerRunRow from './ControllerRunRow.svelte'

	export let runs: Experiment[] = []
	export let selectedId: number | null = null
	export let endNote: string = ''

	/** The card's fold (see CollapsibleCard). */
	export let toggled: boolean | null = null

	const dispatch = createEventDispatcher<{ select: number }>()

	const MAX_OPEN_RUNS = 20   // a longer table starts folded
	const runCols = ['run', 'status', 'START (ET)', 'END (ET)', 'wall min', 'maxrss GB', 'genome']
	const endCols = ['stable %', 'err °', 'steady °', 'alt m', 'pos m', 'pos_hold m', 'dz_hold m', 'fails']
</script>

<CollapsibleCard bind:toggled title="Runs ({runs.length})" summary={stateSummary(runs)} startOpen={runs.length <= MAX_OPEN_RUNS}>
	{#if runs.length === 0}
		<p class="empty">No runs.</p>
	{:else}
		<div class="scroll">
			<table>
				<thead>
					<tr class="group-row">
						<th colspan={runCols.length}></th>
						<th colspan={endCols.length} class="end-group">END — {endNote || 'in-run figure (no end_note recorded)'}</th>
					</tr>
					<tr>
						{#each runCols as c}
							<th>{c}</th>
						{/each}
						{#each endCols as c}
							<th class="num">{c}</th>
						{/each}
					</tr>
				</thead>
				<tbody>
					{#each runs as run (run.id)}
						<ControllerRunRow
							{run}
							selected={run.id === selectedId}
							on:select={(e) => dispatch('select', e.detail)}
						/>
					{/each}
				</tbody>
			</table>
		</div>
	{/if}
</CollapsibleCard>

<style>
	.empty {
		font-size: 1rem;
		color: var(--text-tertiary);
	}

	.scroll {
		overflow-x: auto;
	}

	th {
		font-size: 1rem;
		text-transform: none;
		padding: 0.3rem 0.6rem;
		white-space: nowrap;
	}

	.num {
		text-align: right;
	}

	.group-row th {
		border-bottom: none;
		background: none;
	}

	.end-group {
		text-align: center;
		color: var(--text-primary);
		border-bottom: 1px solid var(--text-tertiary) !important;
		white-space: normal;
	}
</style>
