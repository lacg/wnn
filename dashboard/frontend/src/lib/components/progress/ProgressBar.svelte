<script lang="ts">
	// One 'x of y' bar: done, running and failed as segments of one track, the rest still waiting.
	import type { ProgressPart } from '$lib/types'

	export let part: ProgressPart

	$: share = (n: number) => part.total === 0 ? 0 : (100 * n) / part.total
	$: text = `${part.done} of ${part.total} ${part.unit} done`
		+ (part.running ? `, ${part.running} running` : '') + (part.failed ? `, ${part.failed} failed` : '')
</script>

<div class="track" role="img" aria-label="{part.label}: {text}" title={text}>
	<span class="done" style="width: {share(part.done)}%"></span>
	<span class="failed" style="width: {share(part.failed)}%"></span>
	<span class="running" style="width: {share(part.running)}%"></span>
</div>

<style>
	.track {
		display: flex;
		width: 100%;
		height: 0.75rem;
		border-radius: 6px;
		overflow: hidden;
		background: rgba(148, 163, 184, 0.18);
	}

	.done { background: var(--accent-green); }
	.failed { background: var(--accent-red); }
	.running {
		background: repeating-linear-gradient(45deg, var(--accent-blue) 0 6px, rgba(59, 130, 246, 0.55) 6px 12px);
	}
</style>
