<script lang="ts">
	// Per-gen chart of one run: err ° (left axis) and stable % (right axis)
	// vs the global gen counter, one colour per phased_ga stage.
	// No iterations (gen-line parse miss / not flown yet) = "no gen lines".
	import { onDestroy } from 'svelte'
	import {
		Chart,
		Legend,
		LineController,
		LineElement,
		LinearScale,
		PointElement,
		Tooltip,
		type ChartDataset,
	} from 'chart.js'
	import type { Iteration } from '$lib/types'
	import { apiGet, makeLatestGuard } from '$lib/api'
	import { groupByStage, stageColor } from './genChartData'

	Chart.register(LineController, LineElement, PointElement, LinearScale, Legend, Tooltip)

	export let experimentId: number | null = null
	export let runName: string = ''

	let iterations: Iteration[] = []
	let loading = false
	let error: string | null = null
	let canvas: HTMLCanvasElement | undefined
	let chart: Chart<'line', { x: number, y: number }[]> | null = null
	const guard = makeLatestGuard()

	/** The run is flying: re-read its gens every LIVE_MS. */
	export let live: boolean = false
	const LIVE_MS = 30000
	let liveTimer: ReturnType<typeof setInterval> | null = null

	$: load(experimentId, true)
	$: if (canvas) draw(iterations)
	$: setLive(live)

	function setLive(on: boolean)
	{
		if (liveTimer) clearInterval(liveTimer)
		liveTimer = on ? setInterval(() => load(experimentId, false), LIVE_MS) : null
	}

	async function load(id: number | null, reset: boolean)
	{
		const token = guard.begin()
		if (reset)
		{
			iterations = []
			error = null
		}
		if (id === null) return
		loading = reset
		try
		{
			const data = await apiGet<Iteration[]>(`/api/experiments/${id}/iterations?limit=100000`)
			if (!guard.isCurrent(token)) return
			iterations = (Array.isArray(data) ? data : []).sort((a, b) => a.iteration_num - b.iteration_num)
		}
		catch (e)
		{
			if (guard.isCurrent(token)) error = e instanceof Error ? e.message : 'Failed to load iterations'
		}
		finally
		{
			if (guard.isCurrent(token)) loading = false
		}
	}

	function datasets(iters: Iteration[]): ChartDataset<'line', { x: number, y: number }[]>[]
	{
		const out: ChartDataset<'line', { x: number, y: number }[]>[] = []
		groupByStage(iters).forEach((g, i) =>
		{
			const color = stageColor(i)
			out.push({ label: `err ° · ${g.stage}`, data: g.err, yAxisID: 'err', borderColor: color, backgroundColor: color, pointRadius: 0, borderWidth: 2 })
			out.push({ label: `stable % · ${g.stage}`, data: g.stable, yAxisID: 'stable', borderColor: color, backgroundColor: color, pointRadius: 0, borderWidth: 1.5, borderDash: [6, 4] })
		})
		return out
	}

	function axis(title: string, position: 'left' | 'right')
	{
		return {
			type: 'linear' as const,
			position,
			title: { display: true, text: title, color: '#94a3b8', font: { size: 16 } },
			ticks: { color: '#94a3b8', font: { size: 16 } },
			grid: { color: position === 'left' ? 'rgba(71, 85, 105, 0.35)' : 'transparent' },
		}
	}

	function draw(iters: Iteration[])
	{
		chart?.destroy()
		chart = null
		if (!canvas || iters.length === 0) return
		chart = new Chart<'line', { x: number, y: number }[]>(canvas, {
			type: 'line',
			data: { datasets: datasets(iters) },
			options: {
				animation: false,
				maintainAspectRatio: false,
				parsing: false,
				interaction: { mode: 'nearest', intersect: false },
				scales: {
					x: { ...axis('gen', 'left'), position: 'bottom' },
					err: axis('err °', 'left'),
					stable: axis('stable %', 'right'),
				},
				plugins: {
					legend: { labels: { color: '#f8fafc', font: { size: 16 } } },
					tooltip: { titleFont: { size: 16 }, bodyFont: { size: 16 } },
				},
			},
		})
	}

	onDestroy(() =>
	{
		chart?.destroy()
		if (liveTimer) clearInterval(liveTimer)
	})
</script>

<div class="card">
	<div class="card-header">
		<span class="card-title">Gens{runName ? ` — ${runName}` : ''}</span>
		<span class="hint">solid = err °, dashed = stable %, colour = stage</span>
	</div>
	{#if experimentId === null}
		<p class="hint">Select a run in the queue or the runs table.</p>
	{:else if loading}
		<p class="hint">Loading gens...</p>
	{:else if error}
		<p class="error">{error}</p>
	{:else if iterations.length === 0}
		<p class="hint">no gen lines</p>
	{/if}
	<div class="chart" class:hidden={iterations.length === 0}>
		<canvas bind:this={canvas}></canvas>
	</div>
</div>

<style>
	.hint {
		font-size: 1rem;
		color: var(--text-tertiary);
		margin: 0;
	}

	.error {
		font-size: 1rem;
		color: var(--accent-red);
	}

	.chart {
		position: relative;
		height: 360px;
	}

	.chart.hidden {
		display: none;
	}
</style>
