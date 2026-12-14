<script lang="ts">
	import { readYaml } from '$lib/yamlApi'
	import { onMount } from 'svelte'
	import type { BestGenome } from '$lib/types'
	import { formatDate } from '$lib/dateFormat'
	import { formatPercent } from '$lib/format'
	import { makeLatestGuard } from '$lib/api'

	let rawGenomes: BestGenome[] = []
	let loading = true
	let error: string | null = null

	// Filters
	let taskType = 'ids'
	let stage = ''
	let idsDataset = ''
	let idsSplit = ''
	let selectedThresholds: Set<string> = new Set()

	// Sorting
	let sortColumn = 'fitnessScore'
	let sortAsc = true

	// Fitness weights (configurable, default: search config CE=0.4/F1=0.3/FPR=0.3)
	let wCe = 0.4
	let wAcc = 0.0
	let wF1 = 0.3
	let wFpr = 0.3
	let showWeights = false

	// Presets for quick selection
	const fitnessPresets = [
		{ label: 'kf5x5 (CE2/F3/R4/A1)', ce: 0.2, acc: 0.1, f1: 0.3, fpr: 0.4 },
		{ label: 'F1 + FPR balanced', ce: 0.0, acc: 0.0, f1: 1.0, fpr: 1.0 },
		{ label: 'F1 focused', ce: 0.0, acc: 0.0, f1: 1.0, fpr: 0.3 },
		{ label: 'FPR focused', ce: 0.0, acc: 0.0, f1: 0.3, fpr: 1.0 },
		{ label: 'All equal', ce: 1.0, acc: 1.0, f1: 1.0, fpr: 1.0 },
		{ label: 'CE only', ce: 1.0, acc: 0.0, f1: 0.0, fpr: 0.0 },
		{ label: 'Custom', ce: -1, acc: -1, f1: -1, fpr: -1 },
	]
	let selectedPreset = 'kf5x5 (CE2/F3/R4/A1)'

	function applyPreset(label: string)
	{
		const preset = fitnessPresets.find(p => p.label === label)
		if (preset && preset.ce >= 0)
		{
			wCe = preset.ce
			wAcc = preset.acc
			wF1 = preset.f1
			wFpr = preset.fpr
		}
		selectedPreset = label
		if (label === 'Custom') showWeights = true
	}

	// Detect when sliders change away from a preset
	function onWeightChange()
	{
		const match = fitnessPresets.find(p =>
			p.ce >= 0 && p.ce === wCe && p.acc === wAcc && p.f1 === wF1 && p.fpr === wFpr
		)
		selectedPreset = match ? match.label : 'Custom'
	}

	interface RankedGenome extends BestGenome {
		fitnessRank: number
		fitnessScore: number
		ceRank: number
		accRank: number
		f1Rank: number
		fprRank: number
		sources: string[]
	}

	const taskTypes = [
		{ value: '', label: 'All Tasks' },
		{ value: 'lm', label: 'Language Model' },
		{ value: 'ids', label: 'IDS' },
	]

	const stages = [
		{ value: '', label: 'All Stages' },
		{ value: 'stage_0', label: 'Stage 0' },
		{ value: 'stage_1', label: 'Stage 1' },
		{ value: 'stage_2', label: 'Stage 2' },
		{ value: 'combined', label: 'Combined' },
	]

	const thresholdModes = [
		{ value: '', label: 'All Thresholds' },
		{ value: 'train_cal', label: 'Train-cal' },
		{ value: 'fixed_05', label: 'Fixed 0.5' },
		{ value: 'platt', label: 'Platt' },
		{ value: 'beta', label: 'Beta' },
		{ value: 'empirical', label: 'Empirical' },
		{ value: 'empirical_cumulative', label: 'Emp-cumul' },
		{ value: 'val_cal', label: 'Oracle' },
	]

	// Drops stale responses on rapid filter changes (old-filter data must not
	// render over the newer filter's results)
	const requestGuard = makeLatestGuard()

	async function fetchGenomes()
	{
		const token = requestGuard.begin()
		loading = true
		error = null
		try
		{
			const params = new URLSearchParams()
			if (taskType) params.set('task_type', taskType)
			if (stage) params.set('stage', stage)
			if (idsDataset) params.set('ids_dataset', idsDataset)
			if (idsSplit) params.set('ids_split', idsSplit)
			params.set('limit', '50000')

			const response = await fetch(`/api/best-genomes?${params}`)
			if (!response.ok) throw new Error('Failed to fetch leaderboard')
			const data = await readYaml(response)
			if (!requestGuard.isCurrent(token)) return
			rawGenomes = data
		}
		catch (e)
		{
			if (!requestGuard.isCurrent(token)) return
			error = e instanceof Error ? e.message : 'Unknown error'
		}
		finally
		{
			if (requestGuard.isCurrent(token)) loading = false
		}
	}

	onMount(fetchGenomes)

	function handleFilterChange()
	{
		fetchGenomes()
	}

	// Deduplicate by genome_hash + threshold_mode.
	// IMPORTANT: keep ALL columns from ONE entry (the one with the best rank
	// or most recent flow). Never cherry-pick columns across entries — that
	// creates "impossible" metric combinations (e.g., F1 from one run + FPR
	// from a different run on different data).
	function deduplicateGenomes(genomes: BestGenome[]): BestGenome[]
	{
		const map = new Map<string, BestGenome & { sources: string[] }>()
		for (const g of genomes)
		{
			const key = `${g.genome_hash}_${g.threshold_mode || 'train_cal'}`
			const existing = map.get(key)
			if (!existing)
			{
				map.set(key, { ...g, sources: [g.metric] })
			}
			else
			{
				if (!existing.sources.includes(g.metric))
				{
					existing.sources.push(g.metric)
				}
				// Keep the entry with better rank (lower = better), or more
				// recent flow_id as tiebreaker. Replace ALL columns together
				// so metrics stay consistent.
				const existingRank = existing.rank ?? Infinity
				const newRank = g.rank ?? Infinity
				const isBetter = newRank < existingRank
					|| (newRank === existingRank && (g.flow_id ?? 0) > (existing.flow_id ?? 0))
				if (isBetter)
				{
					const sources = existing.sources
					Object.assign(existing, g)
					existing.sources = sources
				}
			}
		}
		return Array.from(map.values())
	}

	// Compute fitness ranking using weighted harmonic mean of ranks
	// Extra params (_wCe etc.) aren't used directly — they trigger Svelte reactivity
	function computeFitnessRanking(genomes: BestGenome[], _wCe = 0, _wAcc = 0, _wF1 = 0, _wFpr = 0): RankedGenome[]
	{
		const n = genomes.length
		if (n === 0) return []

		// Assign per-metric ranks
		// CE: lower is better → sort ascending
		const byCe = genomes.map((g, i) => ({ idx: i, val: g.ce }))
			.sort((a, b) => a.val - b.val)
		const ceRanks = new Array(n)
		byCe.forEach((item, rank) =>
		{
			ceRanks[item.idx] = rank + 1
		})

		// Accuracy: higher is better → sort descending
		const byAcc = genomes.map((g, i) => ({ idx: i, val: g.accuracy }))
			.sort((a, b) => b.val - a.val)
		const accRanks = new Array(n)
		byAcc.forEach((item, rank) =>
		{
			accRanks[item.idx] = rank + 1
		})

		// F1: higher is better → sort descending
		const byF1 = genomes.map((g, i) => ({ idx: i, val: g.f1_macro ?? 0 }))
			.sort((a, b) => b.val - a.val)
		const f1Ranks = new Array(n)
		byF1.forEach((item, rank) =>
		{
			f1Ranks[item.idx] = rank + 1
		})

		// FPR: lower is better → sort ascending
		const byFpr = genomes.map((g, i) => ({ idx: i, val: g.fpr ?? 1 }))
			.sort((a, b) => a.val - b.val)
		const fprRanks = new Array(n)
		byFpr.forEach((item, rank) =>
		{
			fprRanks[item.idx] = rank + 1
		})

		// Compute weighted harmonic mean of ranks
		const totalWeight = wCe + wAcc + wF1 + wFpr
		const scored: RankedGenome[] = genomes.map((g, i) =>
		{
			const whm = totalWeight > 0
				? totalWeight / (
					(wCe > 0 ? wCe / ceRanks[i] : 0) +
					(wAcc > 0 ? wAcc / accRanks[i] : 0) +
					(wF1 > 0 ? wF1 / f1Ranks[i] : 0) +
					(wFpr > 0 ? wFpr / fprRanks[i] : 0)
				)
				: n
			return {
				...g,
				fitnessRank: 0,
				fitnessScore: whm,
				ceRank: ceRanks[i],
				accRank: accRanks[i],
				f1Rank: f1Ranks[i],
				fprRank: fprRanks[i],
				sources: (g as any).sources || [g.metric],
			}
		})

		// Sort by fitness score (lower = better) and assign ranks
		scored.sort((a, b) => a.fitnessScore - b.fitnessScore)
		scored.forEach((g, i) =>
		{
			g.fitnessRank = i + 1
		})

		return scored
	}

	// Reactive: recompute whenever rawGenomes, filters, or weights change
	$: deduplicated = deduplicateGenomes(rawGenomes)
	$: filteredByThreshold = selectedThresholds.size > 0
		? deduplicated.filter(g => selectedThresholds.has(g.threshold_mode || 'train_cal'))
		: deduplicated
	$: ranked = computeFitnessRanking(filteredByThreshold, wCe, wAcc, wF1, wFpr)

	function toggleSort(column: string)
	{
		if (sortColumn === column)
		{
			sortAsc = !sortAsc
		}
		else
		{
			sortColumn = column
			// lower-is-better columns default to ascending (best first)
			sortAsc = column === 'fitnessRank' || column === 'fitnessScore' || column === 'ce' || column === 'fpr'
		}
	}

	$: rankedGenomes = [...ranked].sort((a: any, b: any) =>
	{
		const va = a[sortColumn] ?? 0
		const vb = b[sortColumn] ?? 0
		return sortAsc ? va - vb : vb - va
	})

	// Parse bits range from tiers_json like "ClusterGenome(clusters=1, neurons=100, bits=[28-28], ...)"
	function parseBits(tiersJson: string | null): string
	{
		if (!tiersJson) return '-'
		const m = tiersJson.match(/bits=\[([^\]]+)\]/)
		return m ? m[1] : '-'
	}

	// Virtual scrolling
	const ROW_HEIGHT = 41
	const VISIBLE_BUFFER = 5
	let scrollContainer: HTMLDivElement
	let scrollTop = 0
	let containerHeight = 600

	$: totalHeight = rankedGenomes.length * ROW_HEIGHT
	$: startIdx = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - VISIBLE_BUFFER)
	$: endIdx = Math.min(rankedGenomes.length, Math.ceil((scrollTop + containerHeight) / ROW_HEIGHT) + VISIBLE_BUFFER)
	$: visibleGenomes = rankedGenomes.slice(startIdx, endIdx)
	$: topPad = startIdx * ROW_HEIGHT
	$: bottomPad = (rankedGenomes.length - endIdx) * ROW_HEIGHT

	function onScroll()
	{
		scrollTop = scrollContainer.scrollTop
	}

	// Expanded row tracking. Rows are deduplicated per hash+threshold_mode, so
	// expansion must be keyed the same way — keying by hash alone expands every
	// row sharing that hash.
	let expandedKey: string | null = null

	function rowKey(g: BestGenome): string
	{
		return `${g.genome_hash}_${g.threshold_mode || 'train_cal'}`
	}

	function toggleExpand(key: string)
	{
		expandedKey = expandedKey === key ? null : key
	}

	function formatMetric(value: number | null, decimals: number = 4): string
	{
		if (value === null || value === undefined) return '-'
		return value.toFixed(decimals)
	}

	function stageLabel(s: string): string
	{
		switch (s)
		{
			case 'stage_0': return 'S0'
			case 'stage_1': return 'S1'
			case 'stage_2': return 'S2'
			case 'combined': return 'Comb'
			default: return s
		}
	}
</script>

<div class="container">
	<div class="page-header">
		<h1>Best Genomes Leaderboard</h1>
		<p class="subtitle">Ranked by fitness (weighted harmonic mean of metric ranks)</p>
	</div>

	<div class="filters">
		<div class="filter-group">
			<label for="task-type">Task</label>
			<select id="task-type" bind:value={taskType} on:change={handleFilterChange}>
				{#each taskTypes as t}
					<option value={t.value}>{t.label}</option>
				{/each}
			</select>
		</div>
		<div class="filter-group">
			<label for="stage">Stage</label>
			<select id="stage" bind:value={stage} on:change={handleFilterChange}>
				{#each stages as s}
					<option value={s.value}>{s.label}</option>
				{/each}
			</select>
		</div>
		<div class="filter-group">
			<label for="ids-dataset">Dataset</label>
			<select id="ids-dataset" bind:value={idsDataset} on:change={handleFilterChange}>
				<option value="">All Datasets</option>
				<option value="unsw-nb15">UNSW-NB15</option>
				<option value="cicids2017">CICIDS2017</option>
				<option value="ciciot2023">CIC-IoT-2023 (1.3M subsample)</option>
				<option value="ciciot2023_full">CIC-IoT-2023 (full 46M)</option>
			</select>
		</div>
		<div class="filter-group">
			<label for="ids-split">Split</label>
			<select id="ids-split" bind:value={idsSplit} on:change={handleFilterChange}>
				<option value="">All Splits</option>
				<option value="temporal">Temporal</option>
				<option value="random">Random</option>
			</select>
		</div>
		<div class="filter-group threshold-filters" role="group" aria-labelledby="threshold-filter-label">
			<span id="threshold-filter-label" class="filter-group-label">Threshold</span>
			<div class="threshold-checkboxes">
				{#each thresholdModes.filter(t => t.value) as t}
					<label class="threshold-check">
						<input type="checkbox" checked={selectedThresholds.has(t.value)}
							on:change={(e) =>
							{
								if (e.currentTarget.checked)
								{
									selectedThresholds = new Set([...selectedThresholds, t.value])
								}
								else
								{
									selectedThresholds = new Set([...selectedThresholds].filter(v => v !== t.value))
								}
							}} />
						{t.label}
					</label>
				{/each}
			</div>
		</div>
		<div class="filter-group">
			<label for="fitness-preset">Fitness</label>
			<select id="fitness-preset" bind:value={selectedPreset} on:change={() => applyPreset(selectedPreset)}>
				{#each fitnessPresets as p}
					<option value={p.label}>{p.label}</option>
				{/each}
			</select>
		</div>
		<div class="filter-group weight-toggle">
			<button class="weights-btn" on:click={() => showWeights = !showWeights}>
				{showWeights ? 'Hide' : 'Tune'}
			</button>
		</div>
	</div>

	{#if showWeights}
		<div class="weights-panel">
			<div class="weight-control">
				<label for="w-ce">CE: {wCe.toFixed(1)}</label>
				<input id="w-ce" type="range" min="0" max="2" step="0.1" bind:value={wCe} on:input={onWeightChange}>
			</div>
			<div class="weight-control">
				<label for="w-acc">Acc: {wAcc.toFixed(1)}</label>
				<input id="w-acc" type="range" min="0" max="2" step="0.1" bind:value={wAcc} on:input={onWeightChange}>
			</div>
			<div class="weight-control">
				<label for="w-f1">F1: {wF1.toFixed(1)}</label>
				<input id="w-f1" type="range" min="0" max="2" step="0.1" bind:value={wF1} on:input={onWeightChange}>
			</div>
			<div class="weight-control">
				<label for="w-fpr">FPR: {wFpr.toFixed(1)}</label>
				<input id="w-fpr" type="range" min="0" max="2" step="0.1" bind:value={wFpr} on:input={onWeightChange}>
			</div>
		</div>
	{/if}

	{#if loading}
		<div class="loading">Loading leaderboard...</div>
	{:else if error}
		<div class="error">{error}</div>
	{:else if rankedGenomes.length === 0}
		<div class="empty">
			<p>No genomes in the leaderboard yet.</p>
			<p class="hint">Run experiments with a test evaluation to populate the leaderboard.</p>
		</div>
	{:else}
		<div class="leaderboard-table">
			<div class="virtual-scroll" bind:this={scrollContainer} on:scroll={onScroll} bind:clientHeight={containerHeight}>
				<table>
					<thead>
						<tr>
							<th class="col-rank sortable" on:click={() => toggleSort('fitnessRank')}>Rank {sortColumn === 'fitnessRank' ? (sortAsc ? '▲' : '▼') : ''}</th>
							<th class="col-score sortable" on:click={() => toggleSort('fitnessScore')}>Score {sortColumn === 'fitnessScore' ? (sortAsc ? '▲' : '▼') : ''}</th>
							<th class="col-task">Task</th>
							<th class="col-threshold">Threshold</th>
							<th class="col-f1 sortable" on:click={() => toggleSort('f1_macro')}>F1 {sortColumn === 'f1_macro' ? (sortAsc ? '▲' : '▼') : ''}</th>
							<th class="col-fpr sortable" on:click={() => toggleSort('fpr')}>FPR {sortColumn === 'fpr' ? (sortAsc ? '▲' : '▼') : ''}</th>
							<th class="col-acc sortable" on:click={() => toggleSort('accuracy')}>Accuracy {sortColumn === 'accuracy' ? (sortAsc ? '▲' : '▼') : ''}</th>
							<th class="col-ce sortable" on:click={() => toggleSort('ce')}>CE {sortColumn === 'ce' ? (sortAsc ? '▲' : '▼') : ''}</th>
							<th class="col-arch">Neurons</th>
							<th class="col-bits">Bits</th>
							<th class="col-flow">Flow</th>
						</tr>
					</thead>
					<tbody>
						<tr style="height: {topPad}px"><td colspan="11"></td></tr>
						{#each visibleGenomes as genome (rowKey(genome))}
							<tr
								class="genome-row"
								class:expanded={expandedKey === rowKey(genome)}
								on:click={() => toggleExpand(rowKey(genome))}
							>
								<td class="col-rank">
									<span class="rank-badge" class:rank-1={genome.fitnessRank === 1} class:rank-2={genome.fitnessRank === 2} class:rank-3={genome.fitnessRank === 3}>
										{genome.fitnessRank}
									</span>
								</td>
								<td class="col-score mono">{genome.fitnessScore.toFixed(1)}</td>
								<td class="col-task">
									<span class="tag tag-{genome.task_type}">{genome.task_type.toUpperCase()}</span>
								</td>
								<td class="col-threshold">
									<span class="tag tag-threshold">{genome.threshold_mode || 'train_cal'}</span>
								</td>
								<td class="col-f1 mono">{genome.f1_macro !== null ? formatPercent(genome.f1_macro) : '-'}</td>
								<td class="col-fpr mono">{genome.fpr !== null ? formatPercent(genome.fpr) : '-'}</td>
								<td class="col-acc mono">{formatPercent(genome.accuracy)}</td>
								<td class="col-ce mono">{formatMetric(genome.ce)}</td>
								<td class="col-arch mono">{genome.total_neurons ?? '-'}</td>
								<td class="col-bits mono">{parseBits(genome.tiers_json)}</td>
								<td class="col-flow">
									{#if genome.flow_id}
										<a href="/flows/{genome.flow_id}" class="flow-link" on:click|stopPropagation>F{genome.flow_id}</a>
									{:else}
										-
									{/if}
								</td>
							</tr>
							{#if expandedKey === rowKey(genome)}
								<tr class="detail-row">
									<td colspan="11">
										<div class="detail-content">
											<div class="detail-grid">
												<div class="detail-item">
													<span class="detail-label">Genome Hash</span>
													<span class="detail-value mono">{genome.genome_hash}</span>
												</div>
												<div class="detail-item">
													<span class="detail-label">Per-Metric Ranks</span>
													<span class="detail-value mono">CE: #{genome.ceRank} | Acc: #{genome.accRank} | F1: #{genome.f1Rank} | FPR: #{genome.fprRank}</span>
												</div>
												<div class="detail-item">
													<span class="detail-label">Stage</span>
													<span class="detail-value">{stageLabel(genome.stage)}</span>
												</div>
												<div class="detail-item">
													<span class="detail-label">Sources</span>
													<span class="detail-value">{genome.sources.join(', ')}</span>
												</div>
												<div class="detail-item">
													<span class="detail-label">Architecture</span>
													<span class="detail-value">{genome.architecture_type_str ?? 'unknown'}</span>
												</div>
												{#if genome.tiers_json}
													<div class="detail-item">
														<span class="detail-label">Config</span>
														<span class="detail-value mono">{genome.tiers_json}</span>
													</div>
												{/if}
												<div class="detail-item">
													<span class="detail-label">Clusters</span>
													<span class="detail-value">{genome.total_clusters ?? '-'}</span>
												</div>
												<div class="detail-item">
													<span class="detail-label">Experiment</span>
													<span class="detail-value">
														{#if genome.experiment_id}
															<a href="/experiments/{genome.experiment_id}" on:click|stopPropagation>E{genome.experiment_id}</a>
														{:else}
															-
														{/if}
													</span>
												</div>
												<div class="detail-item">
													<span class="detail-label">Created</span>
													<span class="detail-value">{formatDate(genome.created_at)}</span>
												</div>
												{#if genome.hf_repo_id}
													<div class="detail-item">
														<span class="detail-label">HuggingFace</span>
														<span class="detail-value">{genome.hf_repo_id}</span>
													</div>
												{/if}
											</div>
										</div>
									</td>
								</tr>
							{/if}
						{/each}
						<tr style="height: {bottomPad}px"><td colspan="11"></td></tr>
					</tbody>
				</table>
			</div>
		</div>
		<div class="count">{rankedGenomes.length} unique genome{rankedGenomes.length !== 1 ? 's' : ''} (from {rawGenomes.length} entries)</div>
	{/if}
</div>

<style>
	.page-header {
		margin-bottom: 1.5rem;
	}

	.page-header h1 {
		font-size: 1.5rem;
		font-weight: 600;
		color: var(--text-primary);
		margin-bottom: 0.25rem;
	}

	.subtitle {
		color: var(--text-secondary);
		font-size: 1rem;
	}

	.filters {
		display: flex;
		gap: 1rem;
		margin-bottom: 1rem;
		flex-wrap: wrap;
		align-items: flex-end;
	}

	.filter-group {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
	}

	.filter-group label,
	.filter-group .filter-group-label {
		font-size: 1rem;
		color: var(--text-secondary);
	}

	.filter-group select {
		background: var(--bg-secondary);
		color: var(--text-primary);
		border: 1px solid var(--glass-border);
		border-radius: 6px;
		padding: 0.5rem 0.75rem;
		font-size: 1rem;
		cursor: pointer;
		min-width: 140px;
	}

	.filter-group select:focus {
		outline: none;
		border-color: var(--accent-blue);
	}

	.weights-btn {
		background: var(--bg-secondary);
		color: var(--text-primary);
		border: 1px solid var(--glass-border);
		border-radius: 6px;
		padding: 0.5rem 0.75rem;
		font-size: 1rem;
		cursor: pointer;
	}

	.weights-btn:hover {
		border-color: var(--accent-blue);
	}

	.weights-panel {
		display: flex;
		gap: 1.5rem;
		margin-bottom: 1.5rem;
		padding: 1rem;
		background: var(--glass-bg);
		border: 1px solid var(--glass-border);
		border-radius: 8px;
		flex-wrap: wrap;
	}

	.weight-control {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		min-width: 120px;
	}

	.weight-control label {
		font-size: 1rem;
		color: var(--text-secondary);
		font-family: 'JetBrains Mono', monospace;
	}

	.weight-control input[type="range"] {
		width: 100%;
		accent-color: var(--accent-blue);
	}

	.leaderboard-table {
		background: var(--glass-bg);
		backdrop-filter: blur(var(--glass-blur));
		-webkit-backdrop-filter: blur(var(--glass-blur));
		border: 1px solid var(--glass-border);
		border-radius: 12px;
		overflow: hidden;
	}

	table {
		width: 100%;
		border-collapse: collapse;
		table-layout: fixed;
	}

	thead {
		position: sticky;
		top: 0;
		z-index: 1;
		background: rgba(15, 23, 42, 0.95);
		backdrop-filter: blur(8px);
	}

	th {
		font-size: 1rem;
		font-weight: 600;
		color: var(--text-secondary);
		text-align: left;
		padding: 0.75rem 1rem;
		border-bottom: 1px solid var(--glass-border);
		white-space: nowrap;
	}

	td {
		font-size: 1rem;
		padding: 0.625rem 1rem;
		border-bottom: 1px solid rgba(148, 163, 184, 0.08);
		color: var(--text-primary);
	}

	.mono {
		font-family: 'JetBrains Mono', monospace;
	}

	.genome-row {
		cursor: pointer;
		transition: background 0.15s;
	}

	.genome-row:hover {
		background: rgba(51, 65, 85, 0.3);
	}

	.genome-row.expanded {
		background: rgba(51, 65, 85, 0.2);
	}

	.rank-badge {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		width: 2rem;
		height: 2rem;
		border-radius: 50%;
		font-weight: 700;
		font-size: 1rem;
		background: rgba(51, 65, 85, 0.5);
		color: var(--text-secondary);
	}

	.rank-1 {
		background: rgba(234, 179, 8, 0.2);
		color: var(--accent-yellow);
		box-shadow: 0 0 8px rgba(234, 179, 8, 0.3);
	}

	.rank-2 {
		background: rgba(148, 163, 184, 0.2);
		color: var(--text-primary);
	}

	.rank-3 {
		background: rgba(180, 120, 60, 0.2);
		color: #c8956c;
	}

	.tag {
		display: inline-block;
		padding: 0.125rem 0.5rem;
		border-radius: 4px;
		font-size: 1rem;
		font-weight: 600;
	}

	.tag-lm {
		background: rgba(59, 130, 246, 0.15);
		color: var(--accent-blue);
	}

	.tag-ids {
		background: rgba(34, 197, 94, 0.15);
		color: var(--accent-green);
	}

	.flow-link {
		color: var(--accent-blue);
		text-decoration: none;
	}

	.flow-link:hover {
		text-decoration: underline;
	}

	.detail-row td {
		padding: 0;
		border-bottom: 1px solid var(--glass-border);
	}

	.detail-content {
		padding: 1rem 1.5rem;
		background: rgba(15, 23, 42, 0.4);
	}

	.detail-grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
		gap: 1rem;
	}

	.detail-item {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
	}

	.detail-label {
		font-size: 1rem;
		color: var(--text-secondary);
	}

	.detail-value {
		font-size: 1rem;
		color: var(--text-primary);
		word-break: break-all;
	}

	.detail-value a {
		color: var(--accent-blue);
		text-decoration: none;
	}

	.detail-value a:hover {
		text-decoration: underline;
	}

	.count {
		margin-top: 1rem;
		font-size: 1rem;
		color: var(--text-secondary);
		text-align: right;
	}

	.loading, .error, .empty {
		text-align: center;
		padding: 3rem;
		color: var(--text-secondary);
		font-size: 1rem;
	}

	.error {
		color: var(--accent-red);
	}

	.hint {
		font-size: 1rem;
		color: var(--text-tertiary);
		margin-top: 0.5rem;
	}

	.col-rank { width: 55px; text-align: center; }
	.col-score { width: 55px; text-align: center; }
	.col-task { width: 50px; }
	.col-threshold { width: 110px; }
	.col-f1, .col-fpr, .col-ce, .col-bits { width: 75px; text-align: center; }
	.col-acc { width: 75px; text-align: center; }
	.col-arch { width: 60px; text-align: center; }
	.col-flow { width: 50px; }

	.virtual-scroll {
		max-height: 75vh;
		overflow-y: auto;
		overflow-x: hidden;
	}

	.virtual-scroll table {
		width: 100%;
		border-collapse: collapse;
	}

	.sortable {
		cursor: pointer;
		user-select: none;
	}
	.sortable:hover {
		color: var(--accent-blue);
	}

	.tag-threshold {
		font-size: 1rem;
		opacity: 0.7;
	}

	.threshold-filters {
		flex: 2;
	}

	.threshold-checkboxes {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 0.75rem;
	}

	.threshold-check {
		display: flex;
		align-items: center;
		gap: 0.25rem;
		font-size: 1rem;
		color: var(--text-secondary);
		cursor: pointer;
	}

	.threshold-check input {
		cursor: pointer;
	}
</style>
