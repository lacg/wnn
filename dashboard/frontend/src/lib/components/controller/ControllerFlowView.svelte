<script lang="ts">
	// Controller flow page body (CTRL-124 P1, read-only mirror). The whole flow: how far it is, the results over all seeds,
	// then the details per seed (queue grid, runs table, facts, log). A picked run: only that run's results, gens, stage table, scoring and log lines.
	// Nothing here can start or change a run.
	import { goto } from '$app/navigation'
	import { page } from '$app/stores'
	import type { Experiment, Flow, FlowReport } from '$lib/types'
	import { apiGet, makeLatestGuard } from '$lib/api'
	import { controllerParams, endNote, flowArms, flowSeeds, runParams, sortedRuns } from '$lib/controller'
	import { doneSummary, pilotControllerRows, pilotSeedRows } from '$lib/progress'
	import ProgressMatrix from '$lib/components/progress/ProgressMatrix.svelte'
	import ProgressParts from '$lib/components/progress/ProgressParts.svelte'
	import CollapsibleCard from './CollapsibleCard.svelte'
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
	let seedsToggled: boolean | null = null
	let controllersToggled: boolean | null = null
	const reportsGuard = makeLatestGuard()

	$: runs = sortedRuns(experiments)
	$: arms = flowArms(flow, runs)
	$: seeds = flowSeeds(flow, runs)
	$: note = endNote(flow, runs)
	$: parts = controllerParams(flow).progress ?? []
	$: pilot = runs.some((r) => runParams(r).kind === 'gate')
	$: seedRows = pilotSeedRows(runs, seeds)
	$: controllerRows = pilotControllerRows(runs)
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
	{#if parts.length > 0}
		<div class="card">
			<div class="card-header"><span class="card-title">Progress</span></div>
			<ProgressParts {parts} />
			{#if controllerParams(flow).note}
				<p class="hint">{controllerParams(flow).note}</p>
			{/if}
		</div>
	{/if}
	{#if pilot}
		<CollapsibleCard bind:toggled={seedsToggled} title="By seed" summary={doneSummary(seedRows.slice(1), 'seeds')} startOpen={false}>
			<ProgressMatrix rows={seedRows} totalFirst />
			<p class="hint">s1 also carries the controllers that are not trained per seed (MPCOF, est-fed, PID, LQI, Mellinger).</p>
		</CollapsibleCard>
		<CollapsibleCard bind:toggled={controllersToggled} title="By controller, all seeds together" summary={doneSummary(controllerRows, 'controllers')} startOpen={false}>
			<ProgressMatrix rows={controllerRows} />
		</CollapsibleCard>
	{/if}
	<ControllerReports {reports} />
	<ControllerQueueGrid {arms} {seeds} {runs} startOpen={!pilot && parts.length === 0} bind:toggled={queueToggled} on:select={(e) => show(e.detail)} />
	<ControllerRunsTable {runs} endNote={note} bind:toggled={runsToggled} on:select={(e) => show(e.detail)} />
	<ControllerHeaderCard {flow} />
{/if}

{#if reportsError}
	<p class="error">Reports: {reportsError}</p>
{/if}

<RunsLogFeed {reports} selectedTag={picked ? (runParams(picked).tag ?? picked.name) : null} />

<style>
	.hint {
		font-size: 1rem;
		color: var(--text-secondary);
		margin: 0.75rem 0 0;
	}

	.error {
		font-size: 1rem;
		color: var(--accent-red);
	}
</style>
