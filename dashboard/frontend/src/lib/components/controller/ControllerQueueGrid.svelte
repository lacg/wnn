<script lang="ts">
	// Queue grid: rows = arms, columns = seeds. Clicking a cell selects its run.
	import { createEventDispatcher } from 'svelte'
	import type { ControllerArm, Experiment } from '$lib/types'
	import { cellRuns, runParams, stateSummary } from '$lib/controller'
	import CollapsibleCard from './CollapsibleCard.svelte'
	import QueueGridCell from './QueueGridCell.svelte'

	export let arms: ControllerArm[] = []
	export let seeds: number[] = []
	export let runs: Experiment[] = []
	export let selectedId: number | null = null

	/** Unfolded at first; the page folds it when the progress card already says how far the seeds are. */
	export let startOpen: boolean = true

	const FLIGHTS = 'done · failed · void (cancelled) · flying · waiting'
	$: legend = runs.some((r) => runParams(r).kind === 'gate') ? `${FLIGHTS} · gate = pre-check (checking, then passed)` : FLIGHTS

	/** The card's fold (see CollapsibleCard). */
	export let toggled: boolean | null = null

	const dispatch = createEventDispatcher<{ select: number }>()
</script>

<CollapsibleCard bind:toggled title="Every seed, one by one" summary={stateSummary(runs)} {startOpen}>
	<p class="legend">{legend}</p>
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
</CollapsibleCard>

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
