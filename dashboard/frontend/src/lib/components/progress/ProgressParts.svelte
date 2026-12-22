<script lang="ts">
	// One line per part: label, bar, percentage, 'x of y', what is happening now.
	import type { ProgressPart } from '$lib/types'
	import { fmtHours, fmtPercent, hoursLeft, isDone } from '$lib/progress'
	import ProgressBar from './ProgressBar.svelte'

	export let parts: ProgressPart[] = []

	function now(p: ProgressPart): string
	{
		const bits: string[] = []
		if (p.failed) bits.push(`${p.failed} failed`)
		if (p.running) bits.push(p.total === 1 ? 'running' : `${p.running} running`)
		const left = hoursLeft(p, Date.now())
		if (left !== null) bits.push(p.longest_first ? `at most ${fmtHours(left)} left` : `about ${fmtHours(left)} left at this pace`)
		if (bits.length === 0) bits.push(isDone(p) ? 'done' : p.done > 0 && !p.waiting ? 'under way' : 'waiting')
		return bits.join(' · ')
	}
</script>

<div class="parts">
	{#each parts as p (p.label)}
		<span class="label">{p.label}</span>
		<ProgressBar part={p} />
		<span class="percent">{fmtPercent(p)}</span>
		<span class="count">{p.done.toLocaleString('en-US')} of {p.total.toLocaleString('en-US')} {p.unit}</span>
		<span class="now" class:bad={p.failed > 0}>{now(p)}</span>
	{/each}
</div>

<style>
	.parts {
		display: grid;
		grid-template-columns: minmax(6rem, max-content) minmax(8rem, 1fr) max-content max-content minmax(6rem, max-content);
		align-items: center;
		gap: 0.6rem 1rem;
		font-size: 1rem;
	}

	.label { font-weight: 600; }
	.percent { font-weight: 600; text-align: right; }
	.percent, .count { font-variant-numeric: tabular-nums; }
	.now { color: var(--text-secondary); }
	.now.bad { color: var(--accent-red); }

	@media (max-width: 700px) {
		.parts { grid-template-columns: 1fr max-content; }
	}
</style>
