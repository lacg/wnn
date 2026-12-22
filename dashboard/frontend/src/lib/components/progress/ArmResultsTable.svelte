<script lang="ts">
	// The arms' all-in reads (TEST), one row per arm over its finished seeds: the standard table's own cells.
	import type { ArmResult } from '$lib/types'

	export let results: ArmResult[] = []
</script>

<div class="scroll">
	<table>
		<thead>
			<tr><th>arm</th><th class="num">seeds</th><th class="num">succ %</th><th class="num">stable %</th><th class="num">err °</th><th class="num">pos m</th></tr>
		</thead>
		<tbody>
			{#each results as r (r.arm)}
				<tr>
					<td class="arm">{r.arm}</td>
					<td class="num">{r.n}</td>
					<td class="num">{r.succ ?? '-'}</td>
					<td class="num">{r.stable ?? '-'}</td>
					<td class="num">{r.err ?? '-'}</td>
					<td class="num">{r.pos ?? '-'}</td>
				</tr>
			{/each}
		</tbody>
	</table>
</div>

<style>
	.scroll { overflow-x: auto; }

	th, td {
		font-size: 1rem;
		text-transform: none;
		padding: 0.3rem 0.75rem;
	}

	.num {
		text-align: right;
		font-variant-numeric: tabular-nums;
	}

	.arm { font-weight: 600; }
</style>
