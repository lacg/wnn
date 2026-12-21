<script lang="ts">
	// Controller flow page body (CTRL-124 P1, read-only mirror). The whole flow: header, queue grid, runs table, the
	// standard tables, the log. A picked run: only that run's results, gens, stage table, scoring and log lines.
	// Nothing here can start or change a run.
	import { goto } from '$app/navigation'
	import { page } from '$app/stores'
	import type { Experiment, Flow, FlowReport } from '$lib/types'
	import { apiGet, makeLatestGuard } from '$lib/api'
	import { endNote, flowArms, flowSeeds, runParams, sortedRuns } from '$lib/controller'
	import ControllerHeaderCard from './ControllerHeaderCard.svelte'
	import ControllerQueueGrid from './ControllerQueueGrid.svelte'
	import ControllerRunDetail from './ControllerRunDetail.svelte'
	import ControllerRunsTable from './ControllerRunsTable.svelte'
	import ControllerGenChart from './ControllerGenChart.svelte'
	import ControllerStageTable from './ControllerStageTable.svelte'
	import ControllerScoring from './ControllerScoring.svelte'
	import ControllerReports from './ControllerReports.svelte'
	import RunsLogFeed from './RunsLogFeed.svelte'

	export let flow: Flow
	export let experiments: Experiment[] = []

	let reports: FlowReport[] = []
	let reportsError: string | null = null
	// Kept here so that coming back from a run finds the lists as they were left.
	let queueToggled: boolean | null = null
	let runsToggled: boolean | null = null
	const reportsGuard = makeLatestGuard()

	$: runs = sortedRuns(experiments)
	$: arms = flowArms(flow, runs)
	$: seeds = flowSeeds(flow, runs)
	$: note = endNote(flow, runs)
	// The picked run lives in the URL (?run=<id>), so the browser's Back returns to the whole flow.
	$: picked = runs.find((r) => String(r.id) === $page.url.searchParams.get('run')) ?? null

	// Reports change when a run ends or is scored: reload on any run-state change.
	$: runsSignature = `${flow.id}|${flow.status}|` + runs.map((r) => `${r.id}:${r.status}:${r.ended_at ?? ''}`).join(',')
	$: loadReports(runsSignature)

	async function loadReports(_signature: string)
	{
		const token = reportsGuard.begin()
		try
		{
			const data = await apiGet<FlowReport[]>(`/api/flows/${flow.id}/reports`)
			if (!reportsGuard.isCurrent(token)) return
			reports = Array.isArray(data) ? data : []
			reportsError = null
		}
		catch (e)
		{
			if (reportsGuard.isCurrent(token)) reportsError = e instanceof Error ? e.message : 'Failed to load reports'
		}
	}

	function show(id: number | null)
	{
		goto(id === null ? $page.url.pathname : `?run=${id}`, { keepFocus: true })
	}
</script>

{#if picked}
	<ControllerRunDetail run={picked} endNote={note} on:close={() => show(null)} />
	<ControllerGenChart experimentId={picked.id} runName={picked.name} live={picked.status === 'running'} />
	<ControllerStageTable {reports} experimentId={picked.id} runName={picked.name} />
	<ControllerScoring {reports} experimentId={picked.id} runName={picked.name} />
{:else}
	<ControllerHeaderCard {flow} />
	<ControllerQueueGrid {arms} {seeds} {runs} bind:toggled={queueToggled} on:select={(e) => show(e.detail)} />
	<ControllerRunsTable {runs} endNote={note} bind:toggled={runsToggled} on:select={(e) => show(e.detail)} />
	<ControllerReports {reports} />
{/if}

{#if reportsError}
	<p class="error">Reports: {reportsError}</p>
{/if}

<RunsLogFeed {reports} selectedTag={picked ? (runParams(picked).tag ?? picked.name) : null} />

<style>
	.error {
		font-size: 1rem;
		color: var(--accent-red);
	}
</style>
