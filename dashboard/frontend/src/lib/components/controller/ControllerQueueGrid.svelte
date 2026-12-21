<script lang="ts">
	// Queue grid: rows = arms, columns = seeds. Clicking a cell selects its run.
	import { createEventDispatcher } from 'svelte'
	import type { ControllerArm, Experiment } from '$lib/types'
	import { cellRuns, runParams } from '$lib/controller'
	import QueueGridCell from './QueueGridCell.svelte'

	export let arms: ControllerArm[] = []
	export let seeds: number[] = []
	export let runs: Experiment[] = []
	export let selectedId: number | null = null

	const FLIGHTS = 'done · failed · void (cancelled) · flying · waiting'
	$: legend = runs.some((r) => runParams(r).kind === 'gate') ? `${FLIGHTS} · gate = pre-check (checking, then passed)` : FLIGHTS

	const dispatch = createEventDispatcher<{ select: number }>()
</script>

<div class="card">
	<div class="card-header">
		<span class="card-title">Queue</span>
		<span class="legend">{legend}</span>
	</div>
	{#if arms.length === 0 || seeds.length === 0}
		<p class="empty">No arms or seeds recorded for this flow.</p>
	{:else}
		<div class="scroll">
			<table>
				<thead>
					<tr>
						<th>arm</th>
						{#each seeds as seed}
							<th>s{seed}</th>
						{/each}
					</tr>
				</thead>
				<tbody>
					{#each arms as arm}
						<tr>
							<td class="arm">{arm.id}</td>
							{#each seeds as seed}
								<td class="slot">
									<QueueGridCell
										attempts={cellRuns(runs, arm, seed)}
										{selectedId}
										on:select={(e) => dispatch('select', e.detail)}
									/>
								</td>
							{/each}
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	{/if}
</div>

<style>
	.legend, .empty {
		font-size: 1rem;
		color: var(--text-tertiary);
	}

	.scroll {
		overflow-x: auto;
	}

	th, td {
		font-size: 1rem;
		text-transform: none;
		padding: 0.35rem 0.5rem;
		border-bottom: none;
		vertical-align: top;
	}

	.arm {
		font-weight: 600;
		white-space: nowrap;
	}

	.slot {
		min-width: 11rem;
	}

	tr:hover td {
		background: none;
	}
</style>
