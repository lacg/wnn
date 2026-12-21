<script lang="ts">
	// One experiment of the overview: a line with its overall bar; open it for the parts, the result over all seeds and its flows.
	import type { ExperimentGroup } from '$lib/experimentGroups'
	import type { ProgressPart } from '$lib/types'
	import { displayStatus } from '$lib/controller'
	import { getStatusColor } from '$lib/statusColors'
	import { isDone } from '$lib/progress'
	import ArmResultsTable from './ArmResultsTable.svelte'
	import IdsGroupResults from './IdsGroupResults.svelte'
	import ProgressBar from './ProgressBar.svelte'
	import ProgressParts from './ProgressParts.svelte'

	export let group: ExperimentGroup
	export let startOpen: boolean = false

	let toggled: boolean | null = null
	$: open = toggled ?? startOpen
	$: overall = overallPart(group.parts)
	$: headline = group.results.length === 1 ? group.results[0] : null

	/** The experiment's own runs; its rivals keep their own bar below. */
	function seedTotal(parts: ProgressPart[]): number
	{
		return parts.filter((p) => p.unit === 'seeds').reduce((a, p) => a + p.total, 0)
	}

	/** Seeds add up over the arms; a pilot's steps have different units, so they count as steps. */
	function overallPart(parts: ProgressPart[]): ProgressPart
	{
		const sum = (f: 'done' | 'running' | 'failed' | 'total') => parts.reduce((a, p) => a + p[f], 0)
		if (parts.every((p) => p.unit === 'seeds'))
			return { label: group.title, unit: parts.length > 1 ? 'runs' : 'seeds', done: sum('done'), running: sum('running'), failed: sum('failed'), total: sum('total') }
		if (group.state === 'planned')
			return { label: group.title, unit: 'runs', done: 0, running: 0, failed: 0, total: seedTotal(parts) }
		const next = parts.findIndex((p) => !isDone(p))
		return { label: group.title, unit: 'steps', done: parts.filter(isDone).length, running: next >= 0 && group.state === 'running' ? 1 : 0, failed: 0, total: parts.length }
	}
</script>

<div class="card">
	<button class="head" aria-expanded={open} on:click={() => toggled = !open}>
		<span class="arrow">{open ? '▾' : '▸'}</span>
		<span class="name">
			<span class="title">{group.title}</span>
			{#if group.subtitle}<span class="subtitle" title={group.subtitle}>{group.subtitle}</span>{/if}
		</span>
		<span class="bar"><ProgressBar part={overall} /></span>
		<span class="count">{overall.done} of {overall.total} {overall.unit}</span>
		<span class="headline">{headline ? `succ ${headline.succ ?? '-'} % · pos ${headline.pos ?? '-'} m` : ''}</span>
	</button>

	{#if open}
		<div class="body">
			{#if group.kind === 'controller'}
				<ProgressParts parts={group.parts} />
				{#if group.results.length > 0}
					<ArmResultsTable results={group.results} />
				{:else}
					<p class="note">{group.note || 'No all-in result yet.'}</p>
				{/if}
			{:else}
				<IdsGroupResults flows={group.flows} />
			{/if}
			<ul class="flows">
				{#each group.flows as f (f.id)}
					<li>
						<span class="dot" style="background: {getStatusColor(displayStatus(f))}"></span>
						<a href="/flows/{f.id}">F{f.id} {f.name}</a>
						<span class="status">{displayStatus(f)}</span>
					</li>
				{/each}
			</ul>
		</div>
	{/if}
</div>

<style>
	.card { margin-bottom: 0.6rem; }

	.head {
		display: grid;
		grid-template-columns: 1.4rem minmax(14rem, 2fr) minmax(8rem, 1.5fr) 7.5rem 15rem;
		align-items: center;
		gap: 0 1rem;
		width: 100%;
		padding: 0;
		border: none;
		background: none;
		color: var(--text-primary);
		font: inherit;
		font-size: 1rem;
		text-align: left;
		cursor: pointer;
	}

	.arrow {
		font-size: 1.4rem;
		line-height: 1;
		color: var(--text-secondary);
	}

	.name {
		display: flex;
		flex-direction: column;
		min-width: 0;
	}

	.title { font-weight: 600; }

	.subtitle {
		color: var(--text-secondary);
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}

	.count, .headline { font-variant-numeric: tabular-nums; }
	.headline { color: var(--text-secondary); }

	.body {
		display: flex;
		flex-direction: column;
		gap: 1rem;
		margin-top: 0.8rem;
		padding-top: 0.8rem;
		border-top: 1px solid var(--border);
	}

	.note {
		font-size: 1rem;
		color: var(--text-secondary);
		margin: 0;
	}

	.flows {
		list-style: none;
		margin: 0;
		padding: 0;
	}

	.flows li {
		display: flex;
		align-items: center;
		gap: 0.6rem;
		font-size: 1rem;
		padding: 0.15rem 0;
		overflow-wrap: anywhere;
	}

	.flows a { color: #93c5fd; }

	.dot {
		flex: none;
		width: 0.6rem;
		height: 0.6rem;
		border-radius: 50%;
	}

	.status { color: var(--text-secondary); }

	@media (max-width: 900px) {
		.head { grid-template-columns: 1.4rem 1fr max-content; }
		.bar { grid-column: 2 / -1; grid-row: 2; }
		.headline { grid-column: 2 / -1; }
	}
</style>
