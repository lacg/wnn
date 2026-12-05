<script lang="ts">
	// Controller flow page body (CTRL-124 P1, read-only mirror): header, queue
	// grid, runs table, the selected run's gens + stage table, the standard
	// tables and the runs.log feed. Nothing here can start or change a run.
	import type { Experiment, Flow, FlowReport } from '$lib/types'
	import { apiGet, makeLatestGuard } from '$lib/api'
	import { endNote, flowArms, flowSeeds, runParams, sortedRuns } from '$lib/controller'
	import ControllerHeaderCard from './ControllerHeaderCard.svelte'
	import ControllerQueueGrid from './ControllerQueueGrid.svelte'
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
	let pickedId: number | null = null
	const reportsGuard = makeLatestGuard()

	$: runs = sortedRuns(experiments)
	$: arms = flowArms(flow, runs)
	$: seeds = flowSeeds(flow, runs)
	$: note = endNote(flow, runs)
	// The user's pick wins while it exists; otherwise the default run.
	$: selected = runs.find((r) => r.id === pickedId) ?? defaultRun(runs)
	$: selectedId = selected?.id ?? null
	$: selectedTag = selected ? (runParams(selected).tag ?? null) : null

	// Default selection: the flying run, else the last finished one, else the first.
	function defaultRun(rs: Experiment[]): Experiment | null
	{
		const flying = rs.find((r) => r.status === 'running')
		if (flying) return flying
		const done = rs.filter((r) => r.status === 'completed')
		return done.length > 0 ? done[done.length - 1] : (rs[0] ?? null)
	}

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

	function select(e: CustomEvent<number>)
	{
		pickedId = e.detail
	}
</script>

<ControllerHeaderCard {flow} />

<ControllerQueueGrid {arms} {seeds} {runs} {selectedId} on:select={select} />

<ControllerRunsTable {runs} {selectedId} endNote={note} on:select={select} />

<ControllerGenChart experimentId={selectedId} runName={selected?.name ?? ''} live={selected?.status === 'running'} />

<ControllerStageTable {reports} experimentId={selectedId} runName={selected?.name ?? ''} />

<ControllerScoring {reports} experimentId={selectedId} runName={selected?.name ?? ''} />

{#if reportsError}
	<p class="error">Reports: {reportsError}</p>
{/if}

<ControllerReports {reports} />

<RunsLogFeed {reports} {selectedTag} />

<style>
	.error {
		font-size: 1rem;
		color: var(--accent-red);
	}
</style>
