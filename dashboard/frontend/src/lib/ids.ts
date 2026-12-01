/**
 * Shared IDS-task detection. The architecture_type field can be missing on
 * older rows, so fall back to IDS-only signals (best_f1 on iterations,
 * ids-typed experiments) instead of silently rendering LM columns.
 */

import type { Experiment, Flow, Iteration } from './types'

export function isIdsExperiment(experiment: Experiment | null, iterations: Iteration[]): boolean
{
	return experiment?.architecture_type === 'ids'
    || iterations.some(i => i.best_f1 != null)
}

export function isIdsFlow(flow: Flow | null, experiments: Experiment[]): boolean
{
	return flow?.config?.params?.architecture_type === 'ids'
    || experiments.some(e => e.architecture_type === 'ids')
}

/**
 * Multiclass IDS detection. Primary signal is the flow param; the metadata
 * fallback covers contexts where the flow config isn't loaded (multiclass
 * threshold_metadata carries decode-mode keys, 'argmax' being unconditional).
 */
export function isMulticlassFlow(flow: Flow | null): boolean
{
	return flow?.config?.params?.ids_classification === 'multi'
}

export function hasMulticlassMetadata(
	summaries: Array<{ threshold_metadata: unknown }>
): boolean
{
	return summaries.some(s => (s.threshold_metadata as { argmax?: unknown } | null)?.argmax != null)
}

/** One graft source's chosen candidate (W, q per stratum). */
export interface GraftChoice
{
	source: string
	widths: number[]
	qs: number[]
	isBaseline: boolean
}

/**
 * Chosen (W, q) per graft source from `experiments.extra_metrics.graft`
 * (docs/ids_focused_graft_phase_design.md §4). Accepted shapes for `sources`:
 * a map `{source: {chosen: {widths, qs}, ...}}` or a list
 * `[{source, chosen: {widths, qs}, ...}]`. Every q == 0 (or empty) = the
 * baseline won (no graft) — a reportable result, not a failure.
 */
export function graftChoices(extraMetrics: unknown): GraftChoice[]
{
	const graft = (extraMetrics as { graft?: { sources?: unknown } } | null | undefined)?.graft
	const sources = graft?.sources
	if (!sources || typeof sources !== 'object') return []
	const entries: [string, unknown][] = Array.isArray(sources)
		? sources.map((s, i) => [String((s as { source?: unknown })?.source ?? i), s])
		: Object.entries(sources as Record<string, unknown>)
	const out: GraftChoice[] = []
	for (const [source, entry] of entries)
	{
		const chosen = (entry as { chosen?: { widths?: unknown, qs?: unknown } } | null)?.chosen
		if (!chosen) continue
		const widths = Array.isArray(chosen.widths) ? chosen.widths.map(Number) : []
		const qs = Array.isArray(chosen.qs) ? chosen.qs.map(Number) : []
		out.push({ source, widths, qs, isBaseline: qs.every(q => q === 0) })
	}
	return out
}
