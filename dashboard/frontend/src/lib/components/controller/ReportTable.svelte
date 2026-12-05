<script lang="ts">
	// Generic table block of a report document: title, caption, an optional
	// column-group header row, the header, rows (rules = a border above the
	// row), notes. Knows nothing about what the table holds.
	import type { ReportColumnGroup, ReportTableBlock } from '$lib/types'

	export let block: ReportTableBlock

	interface GroupCell
	{
		name: string
		span: number
	}

	// Group header row: a cell per group (spanning), blank cells elsewhere.
	function groupCells(groups: ReportColumnGroup[], width: number): GroupCell[]
	{
		const cells: GroupCell[] = []
		let col = 0
		const sorted = [...groups].sort((a, b) => a.start - b.start)
		for (const g of sorted)
		{
			if (g.start < col) continue
			if (g.start > col) cells.push({ name: '', span: g.start - col })
			const span = Math.max(1, Math.min(g.span, width - g.start))
			cells.push({ name: g.name, span })
			col = g.start + span
		}
		if (col < width) cells.push({ name: '', span: width - col })
		return cells
	}

	$: width = Math.max(block.header?.length ?? 0, ...(block.rows ?? []).map((r) => r.length))
	$: groups = block.groups?.length ? groupCells(block.groups, width) : []
	$: rules = new Set(block.rules ?? [])
	$: kinds = block.row_kinds ?? []
</script>

<div class="report-table style-{block.style ?? 'plain'}">
	{#if block.title}
		<div class="title">{block.title}</div>
	{/if}
	{#each block.caption ?? [] as line}
		<p class="caption">{line}</p>
	{/each}
	<div class="scroll">
		<table>
			<thead>
				{#if groups.length > 0}
					<tr class="group-row">
						{#each groups as g}
							<th colspan={g.span} class:group={g.name !== ''}>{g.name}</th>
						{/each}
					</tr>
				{/if}
				<tr>
					{#each block.header ?? [] as h, i}
						<th class:num={i > 0}>{h}</th>
					{/each}
				</tr>
			</thead>
			<tbody>
				{#each block.rows ?? [] as row, r}
					<tr class="kind-{kinds[r] ?? 'body'}" class:ruled={rules.has(r)}>
						{#each row as cell, i}
							<td class:num={i > 0}>{cell}</td>
						{/each}
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
	{#each block.notes ?? [] as note}
		<p class="note">{note}</p>
	{/each}
</div>

<style>
	.report-table {
		margin-bottom: 1rem;
	}

	.title {
		font-size: 1rem;
		font-weight: 600;
		color: var(--text-primary);
		margin-bottom: 0.25rem;
	}

	.caption, .note {
		font-size: 1rem;
		color: var(--text-secondary);
		margin: 0 0 0.25rem 0;
	}

	.note {
		margin-top: 0.25rem;
	}

	.scroll {
		overflow-x: auto;
	}

	.style-box .scroll {
		border: 1px solid var(--border);
		border-radius: 6px;
	}

	table {
		width: auto;
		min-width: 100%;
	}

	th, td {
		font-size: 1rem;
		padding: 0.25rem 0.6rem;
		white-space: pre;
		text-transform: none;
		border-bottom: none;
	}

	th {
		border-bottom: 1px solid var(--border);
	}

	.group-row th {
		border-bottom: none;
		text-align: center;
	}

	.group-row th.group {
		border-bottom: 1px solid var(--text-tertiary);
		color: var(--text-primary);
	}

	.num {
		text-align: right;
	}

	tr.ruled td {
		border-top: 1px solid var(--border);
	}

	tr.kind-ref td {
		color: var(--accent-yellow);
	}

	tr.kind-foot td, tr.kind-tail td {
		color: var(--text-secondary);
	}
</style>
