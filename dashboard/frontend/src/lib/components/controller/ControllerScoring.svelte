<script lang="ts">
	// Scoring of the selected run: the newest 'scoring' report with
	// experiment_id = the run, i.e. the driver's --score-run lines from runs.log
	// (TRACK / ALLIN / PROBE / SAT, then SCORE-RUN-END), one text block each.
	import type { FlowReport, ReportDocumentData } from '$lib/types'
	import { latestReport, reportJson } from '$lib/controller'
	import ReportDocument from './ReportDocument.svelte'

	export let reports: FlowReport[] = []
	export let experimentId: number | null = null
	export let runName: string = ''

	$: report = experimentId === null ? null : latestReport(reports, 'scoring', experimentId)
	$: doc = report ? reportJson<ReportDocumentData>(report) : null
</script>

{#if doc}
<div class="card">
	<div class="card-header">
		<span class="card-title">Scoring{runName ? ` — ${runName}` : ''}</span>
	</div>
	<ReportDocument {doc} />
</div>
{/if}
