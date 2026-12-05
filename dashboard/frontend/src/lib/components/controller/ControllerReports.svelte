<script lang="ts">
	// The flow's standard tables (newest 'allin' and 'track' reports), each a
	// generic table document. All are TEST reads.
	import type { FlowReport, ReportDocumentData } from '$lib/types'
	import { latestReport, reportJson } from '$lib/controller'
	import { formatEastern } from '$lib/dateFormat'
	import ReportDocument from './ReportDocument.svelte'

	export let reports: FlowReport[] = []

	const KINDS = [
		{ kind: 'allin', title: 'All-in (hold, 10 s)' },
		{ kind: 'track', title: 'Track (figure-8)' },
	]

	$: docs = KINDS.map((k) =>
	{
		const report = latestReport(reports, k.kind)
		return { ...k, report, doc: report ? reportJson<ReportDocumentData>(report) : null }
	})
</script>

{#each docs as d (d.kind)}
	<div class="card">
		<div class="card-header">
			<span class="card-title">{d.title}</span>
			{#if d.report}
				<span class="hint">generated {formatEastern(d.report.created_at)} ET</span>
			{/if}
		</div>
		{#if d.report}
			<ReportDocument doc={d.doc} />
		{:else}
			<p class="hint">No {d.kind} report for this flow yet.</p>
		{/if}
	</div>
{/each}

<style>
	.hint {
		font-size: 1rem;
		color: var(--text-tertiary);
		margin: 0;
	}
</style>
