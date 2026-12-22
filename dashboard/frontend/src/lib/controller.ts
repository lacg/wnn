/**
 * Controller-flow helpers (CTRL-124 P1, read-only mirror).
 *
 * A controller flow = one controller experiment; its experiment rows = the
 * runs (arm x seed) in queue order. Everything here only READS what the
 * importer / driver wrote into flow.config.params and the run rows.
 */

import type {
	ControllerArm,
	ControllerFlowParams,
	ControllerRunMetrics,
	ControllerRunParams,
	Experiment,
	Flow,
	FlowReport,
	FlowStatus,
} from '$lib/types'
import { parseYaml } from '$lib/yamlApi'

export function isControllerFlow(flow: Flow | null): boolean
{
	return flow?.config?.params?.architecture_type === 'controller'
}

export function controllerParams(flow: Flow): ControllerFlowParams
{
	return (flow.config?.params ?? { architecture_type: 'controller' }) as ControllerFlowParams
}

/**
 * The status to show: an imported controller flow is stored terminal (the stale-flow
 * reapers and worker_swap.py's idle check read flows.status = 'running' as IDS work),
 * so it shows runs.log's reading (params.log_status, 'running' while a run flies).
 */
export function displayStatus(flow: Flow): FlowStatus
{
	const p = flow.config?.params
	return (isControllerFlow(flow) && p?.imported && p?.log_status) ? p.log_status : flow.status
}

export function runParams(exp: Experiment): ControllerRunParams
{
	return (exp.params ?? {}) as ControllerRunParams
}

export function runMetrics(exp: Experiment): ControllerRunMetrics
{
	const m = exp.extra_metrics as unknown
	return (m && typeof m === 'object' ? m : {}) as ControllerRunMetrics
}

/** Number or '-' (null / undefined / NaN). */
export function fmtNum(v: number | null | undefined, digits: number): string
{
	if (v === null || v === undefined || !Number.isFinite(v)) return '-'
	return v.toFixed(digits)
}

export interface RunState
{
	label: string
	cls: string
}

/** A row that is not a flight (params.kind): a pre-check gate is checked, a pilot step runs. */
const KIND_LABELS: Record<string, Record<string, string>> = {
	gate: { completed: 'passed', running: 'checking' },
	step: { running: 'running' }
}

/** Controller vocabulary for a run row's status. */
export function runState(status: string, kind: string = 'run'): RunState
{
	const state = flightState(status)
	return { ...state, label: KIND_LABELS[kind]?.[status] ?? state.label }
}

function flightState(status: string): RunState
{
	switch (status)
	{
		case 'completed': return { label: 'done', cls: 'done' }
		case 'failed': return { label: 'failed', cls: 'failed' }
		case 'cancelled': return { label: 'void', cls: 'void' }
		case 'running': return { label: 'flying', cls: 'flying' }
		case 'paused': return { label: 'paused', cls: 'waiting' }
		default: return { label: 'waiting', cls: 'waiting' }
	}
}

export interface RunResult
{
	label: string
	value: string
}

const RESULT_LABELS: [string, string, number][] = [
	['gate_verdict', 'verdict', 0], ['stable', 'stable %', 1], ['succ', 'succ %', 1], ['err', 'err °', 3], ['steady', 'steady °', 3],
	['pos', 'pos m', 3], ['pos_median', 'pos median m', 3], ['alt', 'alt m', 3], ['pos_hold', 'pos_hold m', 3], ['dz_hold', 'dz_hold m', 3],
	['stable_ref', 'stable % vs teacher', 1], ['err_ref', 'err ° vs teacher', 2], ['sf_return', 'return', 1], ['sf_bar', 'return bar', 1],
	['genome', 'genome', 0], ['wall_min', 'wall min', 0], ['maxrss_gb', 'maxrss GB', 1]
]

/** The run's recorded numbers in reading order (mean ± SD where an SD exists); absent fields are left out. */
export function runResults(run: Experiment): RunResult[]
{
	const m = runMetrics(run) as Record<string, unknown>
	const out: RunResult[] = []
	for (const [key, label, digits] of RESULT_LABELS)
	{
		const v = m[key], sd = m[`${key}_sd`]
		if (typeof v === 'number') out.push({ label, value: fmtNum(v, digits) + (typeof sd === 'number' ? ` ± ${fmtNum(sd, digits)}` : '') })
		else if (typeof v === 'string' && v) out.push({ label, value: v })
	}
	if (typeof m.stable_fail === 'number') out.push({ label: 'fails', value: `${m.stable_fail}/${m.n_eps ?? '?'}` })
	return out
}

/** "5 done · 10 checking · 146 waiting": how many runs are in each state. */
export function stateSummary(runs: Experiment[]): string
{
	const n = new Map<string, number>()
	for (const r of runs)
	{
		const label = runState(r.status, runParams(r).kind).label
		n.set(label, (n.get(label) ?? 0) + 1)
	}
	return [...n].map(([label, count]) => `${count} ${label}`).join(' · ')
}

/** The label of the END-number block: params.end_note, else the first run's. */
export function endNote(flow: Flow, runs: Experiment[]): string
{
	const fromFlow = controllerParams(flow).end_note
	if (fromFlow) return fromFlow
	for (const r of runs)
	{
		const n = runMetrics(r).end_note
		if (n) return n
	}
	return ''
}

/** A report's document: the API hands `json` parsed (a YAML mapping); a string is an embedded YAML document. */
export function reportJson<T>(report: FlowReport): T | null
{
	if (typeof report.json !== 'string') return (report.json ?? null) as T | null
	try
	{
		return parseYaml<T>(report.json)
	}
	catch
	{
		return null
	}
}

/** Newest report of `kind` (optionally of one run), by id. */
export function latestReport(reports: FlowReport[], kind: string, experimentId: number | null = null): FlowReport | null
{
	let best: FlowReport | null = null
	for (const r of reports)
	{
		if (r.kind !== kind) continue
		if (experimentId !== null && r.experiment_id !== experimentId) continue
		if (!best || r.id > best.id) best = r
	}
	return best
}

/** Does a run row belong to this arm? Run params.arm may be the arm id or its registry arm. */
export function runIsArm(run: Experiment, arm: ControllerArm): boolean
{
	const a = runParams(run).arm
	return !!a && (a === arm.id || a === arm.registry_arm)
}

/** Arms of the flow: the spec's arms, plus any arm seen only in the run rows. */
export function flowArms(flow: Flow, runs: Experiment[]): ControllerArm[]
{
	const arms = [...(controllerParams(flow).arms ?? [])]
	for (const r of runs)
	{
		const a = runParams(r).arm
		if (a && !arms.some((x) => x.id === a || x.registry_arm === a)) arms.push({ id: a, what: runParams(r).what })
	}
	return arms
}

/** Seeds of the flow: params.seeds plus any seed seen in the run rows, ascending. */
export function flowSeeds(flow: Flow, runs: Experiment[]): number[]
{
	const seeds = new Set<number>(controllerParams(flow).seeds ?? [])
	for (const r of runs)
	{
		const s = runParams(r).seed
		if (typeof s === 'number') seeds.add(s)
	}
	return [...seeds].sort((a, b) => a - b)
}

/** Runs sorted by queue order. */
export function sortedRuns(runs: Experiment[]): Experiment[]
{
	return [...runs].sort((a, b) => (a.sequence_order ?? 0) - (b.sequence_order ?? 0) || a.id - b.id)
}

/** All attempts of one (arm, seed), queue order (the last one is the current). */
export function cellRuns(runs: Experiment[], arm: ControllerArm, seed: number): Experiment[]
{
	return sortedRuns(runs).filter((r) => runIsArm(r, arm) && runParams(r).seed === seed)
}
