<script lang="ts">
	// All runs of the flow in queue order. The END numbers are the in-run
	// figure labelled by the spec's end_note — never "the read".
	import { createEventDispatcher } from 'svelte'
	import type { Experiment } from '$lib/types'
	import ControllerRunRow from './ControllerRunRow.svelte'

	export let runs: Experiment[] = []
	export let selectedId: number | null = null
	export let endNote: string = ''

	const dispatch = createEventDispatcher<{ select: number }>()

	const runCols = ['run', 'status', 'START (ET)', 'END (ET)', 'wall min', 'maxrss GB', 'genome']
	const endCols = ['stable %', 'err °', 'steady °', 'alt m', 'pos m', 'pos_hold m', 'dz_hold m', 'fails']
</script>

<div class="card">
	<div class="card-header">
		<span class="card-title">Runs ({runs.length})</span>
	</div>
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
</div>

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
