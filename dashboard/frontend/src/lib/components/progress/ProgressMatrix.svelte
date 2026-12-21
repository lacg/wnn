<script lang="ts">
	// Rows x parts, each cell a bar with its count (e.g. seeds on rows, pilot stages on columns).
	import type { ProgressRow } from '$lib/progress'
	import { percent } from '$lib/progress'
	import ProgressBar from './ProgressBar.svelte'

	export let rows: ProgressRow[] = []
	/** The first row is the total of the others. */
	export let totalFirst: boolean = false

	$: columns = rows[0]?.parts ?? []
</script>

<div class="scroll">
	<table>
		<thead>
			<tr>
				<th></th>
				{#each columns as c}
					<th>{c.label}</th>
				{/each}
			</tr>
		</thead>
		<tbody>
			{#each rows as r, i (r.label)}
				<tr class:total={totalFirst && i === 0}>
					<td class="label">{r.label}</td>
					{#each r.parts as p}
						<td>
							{#if p.total > 0}
								<ProgressBar part={p} />
								<span class="count">{p.done.toLocaleString('en-US')} of {p.total.toLocaleString('en-US')} · {percent(p)} %</span>
							{:else}
								<span class="count">not needed</span>
							{/if}
						</td>
					{/each}
				</tr>
			{/each}
		</tbody>
	</table>
</div>

<style>
	.scroll { overflow-x: auto; }

	table { width: 100%; }

	th, td {
		font-size: 1rem;
		text-transform: none;
		padding: 0.4rem 0.75rem;
		border-bottom: none;
		min-width: 10rem;
	}

	.label {
		font-weight: 600;
		white-space: nowrap;
		min-width: 0;
	}

	.total td { border-bottom: 1px solid var(--border); }

	.count {
		color: var(--text-secondary);
		font-variant-numeric: tabular-nums;
	}
</style>
