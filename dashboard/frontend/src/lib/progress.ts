/**
 * 'x of y' arithmetic for progress parts (an arm over its seeds, a pilot step, an IDS experiment).
 */
import type { Experiment, ProgressPart } from '$lib/types'
import { runMetrics, runParams } from '$lib/controller'

export function countStates(label: string, unit: string, states: string[]): ProgressPart
{
	const n = (...s: string[]) => states.filter((x) => s.includes(x)).length
	return { label, unit, done: n('completed'), running: n('running'), failed: n('failed'), total: states.length }
}

export function isDone(p: ProgressPart): boolean
{
	return p.total > 0 && p.done === p.total
}

/** Percentage done; never rounds up to 100 before the last one is in. */
export function percent(p: ProgressPart): number
{
	return p.total === 0 ? 0 : Math.floor((100 * p.done) / p.total)
}

/** The share done for display: one decimal once a part has 1,000 items or more, so a long part visibly moves; never 100 % early. */
export function fmtPercent(p: ProgressPart): string
{
	const digits = p.total >= 1000 ? 1 : 0
	const step = 10 ** digits
	const share = p.total > 0 ? Math.floor(100 * step * p.done / p.total) / step : 0
	return `${share.toFixed(digits)} %`
}

const MIN_DONE_FOR_ETA = 5

/** Hours left at the average pace so far; null when there is too little to go by. */
export function hoursLeft(p: ProgressPart, now: number): number | null
{
	if (!p.started_at || p.done < MIN_DONE_FOR_ETA || p.done >= p.total) return null
	const elapsed = now - new Date(p.started_at).getTime()
	return elapsed > 0 ? (elapsed / p.done) * (p.total - p.done) / 3_600_000 : null
}

export function fmtHours(h: number): string
{
	if (h < 1) return `${Math.max(1, Math.round(h * 60))} min`
	return h < 48 ? `${h.toFixed(1)} h` : `${(h / 24).toFixed(1)} days`
}

export interface ProgressRow
{
	label: string
	parts: ProgressPart[]
}

/** A pilot's pre-check and matrix rows of `runs`, summed into one part each. */
export function pilotParts(runs: Experiment[]): ProgressPart[]
{
	const gates = runs.filter((r) => runParams(r).kind === 'gate')
	const matrix = runs.filter((r) => runParams(r).kind === 'matrix')
	return [countStates('pre-checks', 'checks', gates.map((r) => r.status)), unitsPart(matrix)]
}

function unitsPart(rows: Experiment[]): ProgressPart
{
	const m = rows.map((r) => runMetrics(r) as { units_done?: number, units?: number })
	const sum = (f: 'units_done' | 'units') => m.reduce((a, x) => a + (x[f] ?? 0), 0)
	return { label: 'flights', unit: 'units', done: sum('units_done'), running: 0, failed: 0, total: sum('units') }
}

/** One row over all seeds, then one per seed. */
export function pilotSeedRows(runs: Experiment[], seeds: number[]): ProgressRow[]
{
	const rows = seeds.map((s) => ({ label: `s${s}`, parts: pilotParts(runs.filter((r) => runParams(r).seed === s)) }))
	return [{ label: 'all seeds', parts: pilotParts(runs) }, ...rows]
}

/** One row per controller over all its seeds ('gate TWTMMG hold10' and 'matrix TWTMMG hold10' -> 'TWTMMG'). */
export function pilotControllerRows(runs: Experiment[]): ProgressRow[]
{
	const by = new Map<string, Experiment[]>()
	for (const r of runs)
	{
		const m = /^(?:gate|matrix) (.+) \S+$/.exec(runParams(r).arm ?? '')
		if (m) by.set(m[1], [...(by.get(m[1]) ?? []), r])
	}
	return [...by].map(([label, rows]) => ({ label, parts: pilotParts(rows) }))
}

/** 'pre-checks 3 of 5 seeds · flights 0 of 5 seeds': how many rows have finished each part (rows that skip a part are left out). */
export function doneSummary(rows: ProgressRow[], noun: string): string
{
	return (rows[0]?.parts ?? []).map((c, i) =>
	{
		const mine = rows.map((r) => r.parts[i]).filter((p) => p.total > 0)
		return `${c.label} ${mine.filter(isDone).length} of ${mine.length} ${noun}`
	}).join(' · ')
}
