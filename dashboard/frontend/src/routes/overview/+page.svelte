<script lang="ts">
	// Every experiment at a glance (Luiz 21/12): flows grouped into experiments, how many of how many are done, and the result
	// over all seeds. IDS = one group per arm and dataset; controller = one group per story.
	import { onDestroy, onMount } from 'svelte'
	import type { Flow, FlowReport, PlannedExperiment } from '$lib/types'
	import { apiGet, makeLatestGuard } from '$lib/api'
	import { latestReport, reportJson } from '$lib/controller'
	import { groupFlows, plannedGroup, type GroupState } from '$lib/experimentGroups'
	import ExperimentGroupCard from '$lib/components/progress/ExperimentGroupCard.svelte'

	type Kind = 'all' | 'ids' | 'controller'
	const KINDS: { value: Kind, label: string }[] = [
		{ value: 'all', label: 'All' }, { value: 'ids', label: 'IDS' }, { value: 'controller', label: 'Controller' },
	]
	const SECTIONS: { state: GroupState, title: string }[] = [
		{ state: 'running', title: 'Running now' }, { state: 'waiting', title: 'Waiting' },
		{ state: 'planned', title: 'Planned, not started' },
		{ state: 'finished', title: 'Finished' }, { state: 'stopped', title: 'Stopped before the end' },
	]
	const RECENT = 150          // the newest flows of each kind; older ones on request
	const REFRESH_MS = 60_000

	let kind: Kind = 'all'
	let limit = RECENT
	let flows: Flow[] = []
	let planned: PlannedExperiment[] = []
	let more = false
	let loading = true
	let error: string | null = null
	const guard = makeLatestGuard()

	$: groups = [...planned.map(plannedGroup), ...groupFlows(flows)].filter((g) => kind === 'all' || g.kind === kind)
	$: sections = SECTIONS.map((s) => ({ ...s, groups: groups.filter((g) => g.state === s.state) })).filter((s) => s.groups.length > 0)

	async function load()
	{
		const token = guard.begin()
		try
		{
			const [plan, ...pages] = await Promise.all([
				apiGet<FlowReport[]>('/api/reports?kind=planned'),
				...['ids', 'controller'].map((a) => apiGet<Flow[]>(`/api/flows?limit=${limit}&architecture=${a}`)),
			] as [Promise<FlowReport[]>, ...Promise<Flow[]>[]])
			if (!guard.isCurrent(token)) return
			flows = pages.flat()
			planned = plannedOf(plan)
			more = pages.some((p) => p.length === limit)
			error = null
		}
		catch (e)
		{
			if (guard.isCurrent(token)) error = e instanceof Error ? e.message : 'Failed to load the flows'
		}
		finally
		{
			if (guard.isCurrent(token)) loading = false
		}
	}

	function plannedOf(reports: FlowReport[]): PlannedExperiment[]
	{
		const report = latestReport(Array.isArray(reports) ? reports : [], 'planned')
		return (report ? reportJson<{ experiments?: PlannedExperiment[] }>(report)?.experiments : null) ?? []
	}

	function older()
	{
		limit *= 4
		load()
	}

	let timer: ReturnType<typeof setInterval> | null = null
	onMount(() =>
	{
		load()
		timer = setInterval(load, REFRESH_MS)
	})
	onDestroy(() =>
	{
		if (timer) clearInterval(timer)
	})
</script>

<svelte:head><title>Overview · WNN Dashboard</title></svelte:head>

<div class="container">
	<div class="page-header">
		<h1>Overview</h1>
		<div class="kinds" role="group" aria-label="Kind of experiment">
			{#each KINDS as k}
				<button class="kind" class:active={kind === k.value} aria-pressed={kind === k.value} on:click={() => kind = k.value}>{k.label}</button>
			{/each}
		</div>
	</div>

	{#if error}<p class="error">{error}</p>{/if}
	{#if loading}
		<p class="hint">Loading…</p>
	{:else}
		{#each sections as s (s.state)}
			<h2>{s.title} <span class="hint">{s.groups.length}</span></h2>
			{#each s.groups as g (g.key)}
				<ExperimentGroupCard group={g} startOpen={s.state === 'running'} />
			{/each}
		{/each}
		{#if sections.length === 0}<p class="hint">Nothing here yet.</p>{/if}
		{#if more}<button class="kind" on:click={older}>Show older experiments</button>{/if}
	{/if}
</div>

<style>
	.page-header {
		display: flex;
		justify-content: space-between;
		align-items: center;
		margin: 1rem 0;
	}

	h2 {
		font-size: 1.2rem;
		margin: 1.5rem 0 0.6rem;
	}

	.kinds {
		display: flex;
		gap: 0.5rem;
	}

	.kind {
		font: inherit;
		font-size: 1rem;
		padding: 0.35rem 0.9rem;
		border-radius: 8px;
		border: 1px solid var(--glass-border-highlight);
		background: var(--glass-input-bg);
		color: var(--text-primary);
		cursor: pointer;
	}

	.kind.active { border-color: var(--accent-blue); }

	.hint {
		font-size: 1rem;
		font-weight: 400;
		color: var(--text-secondary);
	}

	.error {
		font-size: 1rem;
		color: var(--accent-red);
	}
</style>
