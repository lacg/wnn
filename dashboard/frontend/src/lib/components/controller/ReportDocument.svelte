<script lang="ts">
	// Generic table document: text blocks as paragraphs (empty text = spacing),
	// table blocks via ReportTable. Knows nothing controller-specific.
	import type { ReportDocumentData } from '$lib/types'
	import ReportTable from './ReportTable.svelte'

	export let doc: ReportDocumentData | null

	$: blocks = Array.isArray(doc?.blocks) ? doc!.blocks : []
</script>

{#if blocks.length === 0}
	<p class="empty">Empty document.</p>
{:else}
	<div class="report-document">
		{#each blocks as block}
			{#if block.type === 'table'}
				<ReportTable {block} />
			{:else if block.type === 'text'}
				{#if block.text.trim() === ''}
					<div class="spacer"></div>
				{:else}
					<p class="text">{block.text}</p>
				{/if}
			{/if}
		{/each}
	</div>
{/if}

<style>
	.text {
		font-size: 1rem;
		color: var(--text-primary);
		margin: 0;
		white-space: pre-wrap;
	}

	.spacer {
		height: 0.75rem;
	}

	.empty {
		font-size: 1rem;
		color: var(--text-tertiary);
	}
</style>
