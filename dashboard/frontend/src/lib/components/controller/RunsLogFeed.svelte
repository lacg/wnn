<script lang="ts">
	// The flow's runs.log lines (report kind 'runs_log'), optionally only the
	// lines that mention the selected run's tag.
	import type { FlowReport, RunsLogLine } from '$lib/types'
	import { latestReport, reportJson } from '$lib/controller'
	import { formatEastern } from '$lib/dateFormat'

	export let reports: FlowReport[] = []
	export let selectedTag: string | null = null

	let onlySelected = false

	// Eastern DD/MM/YYYY HH:MM when the ts parses, else the raw ts verbatim
	function showTs(ts: string): string
	{
		const f = formatEastern(ts)
		return f === '-' ? ts : f
	}

	$: report = latestReport(reports, 'runs_log')
	$: allLines = (report ? reportJson<{ lines?: RunsLogLine[] }>(report)?.lines : null) ?? []
	$: lines = onlySelected && selectedTag
		? allLines.filter((l) => l.text.includes(selectedTag as string))
		: allLines
</script>

<div class="card">
	<div class="card-header">
		<span class="card-title">runs.log ({lines.length} lines)</span>
		<label class="toggle" class:disabled={!selectedTag}>
			<input type="checkbox" bind:checked={onlySelected} disabled={!selectedTag} />
			only the selected run{selectedTag ? ` (${selectedTag})` : ''}
		</label>
	</div>
	{#if !report}
		<p class="hint">No runs.log report for this flow.</p>
	{:else if lines.length === 0}
		<p class="hint">No lines.</p>
	{:else}
		<div class="feed">
			{#each lines as line}
				<div class="line">{#if line.ts}<span class="ts">{showTs(line.ts)}</span>{/if}{line.text}</div>
			{/each}
		</div>
	{/if}
</div>

<style>
	.toggle {
		display: flex;
		align-items: center;
		gap: 0.4rem;
		font-size: 1rem;
		color: var(--text-secondary);
		cursor: pointer;
	}

	.toggle.disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}

	.hint {
		font-size: 1rem;
		color: var(--text-tertiary);
		margin: 0;
	}

	.feed {
		max-height: 28rem;
		overflow: auto;
		font-family: 'JetBrains Mono', monospace;
		font-size: 1rem;
		background: var(--glass-input-bg);
		border-radius: 8px;
		padding: 0.5rem 0.75rem;
	}

	.line {
		white-space: pre;
	}

	.ts {
		color: var(--text-tertiary);
		margin-right: 0.75rem;
	}
</style>
