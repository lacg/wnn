<script lang="ts">
	// An IDS experiment's result over its finished seeds (TEST, best_f1 · margin_val_cal), loaded when the group is opened.
	import { onMount } from 'svelte'
	import type { Flow } from '$lib/types'
	import { IDS_METRICS, loadIdsCell, meanSd, type IdsCell } from '$lib/idsResults'
	import { idsSeed } from '$lib/experimentGroups'

	/** Newest first; a seed that was run again counts with its newest finished flow. */
	export let flows: Flow[] = []

	const NAMES: Record<keyof IdsCell, string> = { f1: 'F1 %', fpr: 'FPR %', acc: 'acc %' }

	let rows: { seed: string, cell: IdsCell }[] = []
	let loading = true
	let error: string | null = null

	onMount(async () =>
	{
		try
		{
			rows = await loadRows()
		}
		catch (e)
		{
			error = e instanceof Error ? e.message : 'Failed to load the results'
		}
		finally
		{
			loading = false
		}
	})

	async function loadRows()
	{
		const newest = new Map<string, Flow>()
		for (const f of flows) if (f.status === 'completed' && !newest.has(idsSeed(f))) newest.set(idsSeed(f), f)
		const cells = await Promise.all([...newest].map(async ([seed, f]) => ({ seed, cell: await loadIdsCell(f.id) })))
		return cells.filter((r): r is { seed: string, cell: IdsCell } => r.cell !== null).sort((a, b) => a.seed.localeCompare(b.seed))
	}
</script>

{#if loading}
	<p class="hint">Loading results…</p>
{:else if error}
	<p class="error">Results: {error}</p>
{:else if rows.length === 0}
	<p class="hint">No finished seed with a result yet.</p>
{:else}
	<table>
		<thead>
			<tr><th>TEST, best_f1 · margin_val_cal</th>{#each IDS_METRICS as m}<th class="num">{NAMES[m]}</th>{/each}</tr>
		</thead>
		<tbody>
			<tr class="mean">
				<td>mean ± SD over {rows.length} {rows.length === 1 ? 'seed' : 'seeds'}</td>
				{#each IDS_METRICS as m}<td class="num">{meanSd(rows.map((r) => r.cell), m)}</td>{/each}
			</tr>
			{#each rows as r (r.seed)}
				<tr class="seed">
					<td>{r.seed}</td>
					{#each IDS_METRICS as m}<td class="num">{(100 * r.cell[m]).toFixed(2)}</td>{/each}
				</tr>
			{/each}
		</tbody>
	</table>
{/if}

<style>
	th, td {
		font-size: 1rem;
		text-transform: none;
		padding: 0.3rem 0.75rem;
	}

	.num {
		text-align: right;
		font-variant-numeric: tabular-nums;
	}

	.mean td { font-weight: 600; }
	.seed td, .hint { color: var(--text-secondary); }

	.hint, .error {
		font-size: 1rem;
		margin: 0;
	}

	.error { color: var(--accent-red); }
</style>
