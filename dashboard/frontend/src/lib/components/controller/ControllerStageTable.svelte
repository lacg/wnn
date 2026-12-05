<script lang="ts">
	// Stage table + HEADLINE of the selected run: the newest 'stage_table'
	// report with experiment_id = the run. A table document renders through
	// the generic ReportDocument; a {lines:[...]} payload as plain lines.
	import type { FlowReport, ReportDocumentData } from '$lib/types'
	import { latestReport, reportJson } from '$lib/controller'
	import ReportDocument from './ReportDocument.svelte'

	export let reports: FlowReport[] = []
	export let experimentId: number | null = null
	export let runName: string = ''

	interface StagePayload
	{
		blocks?: ReportDocumentData['blocks']
		lines?: (string | { text: string })[]
	}

	$: report = experimentId === null ? null : latestReport(reports, 'stage_table', experimentId)
	$: payload = report ? reportJson<StagePayload>(report) : null
	$: lines = (payload?.lines ?? []).map((l) => (typeof l === 'string' ? l : l.text))
</script>

<div class="card">
	<div class="card-header">
		<span class="card-title">Stage table{runName ? ` — ${runName}` : ''}</span>
	</div>
	{#if experimentId === null}
		<p class="hint">Select a run.</p>
	{:else if !payload}
		<p class="hint">No stage table for this run.</p>
	{:else if Array.isArray(payload.blocks)}
		<ReportDocument doc={{ blocks: payload.blocks }} />
	{:else}
		<pre class="lines">{lines.join('\n')}</pre>
	{/if}
</div>

<style>
	.hint {
		font-size: 1rem;
		color: var(--text-tertiary);
		margin: 0;
	}

	.lines {
		font-family: 'JetBrains Mono', monospace;
		font-size: 1rem;
		margin: 0;
		overflow-x: auto;
	}
</style>
