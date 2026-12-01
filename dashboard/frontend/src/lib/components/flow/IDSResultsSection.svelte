<script lang="ts">
	import type { Experiment } from '$lib/types'
	import IDSMetrics from '$lib/components/IDSMetrics.svelte'
	import { graftChoices } from '$lib/ids'

	export let experiments: Experiment[] = []

	$: idsExperiments = experiments.filter(e => e.extra_metrics && e.status === 'completed')
	// Focused-graft phase: the chosen (W, q) per source, from extra_metrics.graft.
	$: graftExperiments = experiments
		.filter(e => e.phase_type === 'graft')
		.map(e => ({ exp: e, choices: graftChoices(e.extra_metrics) }))
		.filter(g => g.choices.length > 0)
</script>

{#if idsExperiments.length > 0}
	<section class="section">
		<h2>IDS Results (Test Set)</h2>
		{#each idsExperiments as exp}
			{#if exp.extra_metrics}
				<IDSMetrics metrics={exp.extra_metrics} title="{exp.name}" />
			{/if}
		{/each}
	</section>
{/if}

{#if graftExperiments.length > 0}
	<section class="section">
		<h2>Graft: chosen (W, q) per source</h2>
		{#each graftExperiments as g}
			<table class="graft-table">
				<thead>
					<tr><th>Source</th><th>W (per stratum)</th><th>q (per stratum)</th><th>Result</th></tr>
				</thead>
				<tbody>
					{#each g.choices as c}
						<tr>
							<td>{c.source}</td>
							<td class="mono">{c.widths.length ? c.widths.join(' / ') : '—'}</td>
							<td class="mono">{c.qs.length ? c.qs.join(' / ') : '—'}</td>
							<td>{c.isBaseline ? 'baseline (no graft)' : 'grafted'}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		{/each}
	</section>
{/if}

<style>
  .section {
    margin-bottom: 2rem;
  }

  h2 {
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 1rem;
  }

  .graft-table {
    border-collapse: collapse;
    font-size: 1rem;
    margin-bottom: 1rem;
  }

  .graft-table th,
  .graft-table td {
    padding: 0.375rem 0.75rem;
    border-bottom: 1px solid var(--border);
    text-align: left;
    color: var(--text-primary);
  }

  .graft-table th {
    font-weight: 600;
    color: var(--text-secondary);
  }

  .mono {
    font-family: var(--font-mono, monospace);
  }
</style>
