/**
 * Flows -> experiments, for the overview page. A controller experiment = one story (its log tags together); an IDS
 * experiment = the flows whose names differ only in the seed ('IDS97-VS15-ciciot-...-r20421' .. '-r20423').
 * A seed that was flown again counts once, with its newest flow.
 */
import type { ArmResult, Flow, PlannedExperiment, ProgressPart } from '$lib/types'
import { controllerParams, displayStatus, isControllerFlow } from '$lib/controller'
import { countStates, isDone } from '$lib/progress'

export type GroupState = 'running' | 'waiting' | 'planned' | 'finished' | 'stopped'

export interface ExperimentGroup
{
	key: string
	kind: 'ids' | 'controller'
	title: string
	subtitle: string
	/** Newest first. */
	flows: Flow[]
	parts: ProgressPart[]
	results: ArmResult[]
	note: string
	state: GroupState
}

const DATASETS = ['unswt', 'unswr', 'ciciot', 'cicids']
const SEED = /-r(\d{4,})(?=-|$)/
const SOURCE = /-src\d+/

export function groupFlows(flows: Flow[]): ExperimentGroup[]
{
	const by = new Map<string, Flow[]>()
	for (const f of [...flows].sort((a, b) => b.id - a.id))
	{
		const key = isControllerFlow(f) ? `ctrl:${controllerParams(f).story || f.name}` : `ids:${f.name.replace(SEED, '').replace(SOURCE, '')}`
		by.set(key, [...(by.get(key) ?? []), f])
	}
	return [...by].map(([key, fs]) => isControllerFlow(fs[0]) ? controllerGroup(key, fs) : idsGroup(key, fs))
}

/** An experiment nobody has launched: its counts from the spec, no flows. */
export function plannedGroup(p: PlannedExperiment): ExperimentGroup
{
	return {
		key: `planned:${p.log_tag}`, kind: 'controller', title: `${p.story} · ${p.title}`, subtitle: `after ${p.waits_for}`,
		flows: [], parts: p.progress, results: [], note: `Starts after ${p.waits_for}.`, state: 'planned',
	}
}

function controllerGroup(key: string, flows: Flow[]): ExperimentGroup
{
	const parts = controllerParts(flows)
	const results = new Map<string, ArmResult>()
	for (const f of flows) for (const r of controllerParams(f).results ?? []) if (!results.has(r.arm)) results.set(r.arm, r)
	return {
		key, kind: 'controller', flows, parts, results: [...results.values()], title: controllerParams(flows[0]).story || flows[0].name,
		subtitle: parts.some((p) => p.unit === 'seeds') ? parts.map((p) => p.label).join(', ') : flows[0].description ?? '',
		note: controllerParams(flows[0]).note ?? '', state: groupState(flows.map(displayStatus), parts),
	}
}

/** Newest flow first, so its state of a seed wins. */
function controllerParts(flows: Flow[]): ProgressPart[]
{
	const out = new Map<string, ProgressPart>()
	const seeds = new Map<string, Record<string, string>>()
	for (const f of flows)
	{
		for (const p of controllerParams(f).progress ?? [])
		{
			if (!p.seed_states)
			{
				if (!out.has(p.label)) out.set(p.label, p)
				continue
			}
			const joined = { ...p.seed_states, ...(seeds.get(p.label) ?? {}) }
			seeds.set(p.label, joined)
			out.set(p.label, { ...countStates(p.label, 'seeds', Object.values(joined)), seed_states: joined })
		}
	}
	return [...out.values()]
}

function idsGroup(key: string, flows: Flow[]): ExperimentGroup
{
	const states: Record<string, string> = {}
	for (const f of flows)
	{
		const seed = idsSeed(f)
		if (!(seed in states)) states[seed] = f.status
	}
	const parts = [{ ...countStates('seeds', 'seeds', Object.values(states)), seed_states: states }]
	const { title, subtitle } = idsTitle(key.slice('ids:'.length))
	return { key, kind: 'ids', title, subtitle, flows, parts, results: [], note: '', state: groupState(flows.map((f) => f.status), parts) }
}

/** The flow's seed, or its own id when the name carries none (then every flow counts). */
export function idsSeed(f: Flow): string
{
	return SEED.exec(f.name)?.[1] ?? `F${f.id}`
}

/** 'IDS97-VS15-ciciot-desir-...' -> 'IDS-97 · VS15 · ciciot', and the rest of the name as the recipe. */
export function idsTitle(name: string): { title: string, subtitle: string }
{
	const tokens = name.split('-')
	const at = tokens.findIndex((t) => DATASETS.includes(t))
	if (at < 0) return { title: name, subtitle: '' }
	const lead = tokens.slice(0, at + 1).map((t) => t.replace(/^IDS(\d)/, 'IDS-$1'))
	return { title: lead.join(' · '), subtitle: tokens.slice(at + 1).join('-') }
}

function groupState(statuses: string[], parts: ProgressPart[]): GroupState
{
	if (statuses.includes('running')) return 'running'
	if (parts.length > 0 && parts.every(isDone)) return 'finished'
	if (statuses.some((s) => s === 'paused' || s === 'queued' || s === 'pending')) return 'waiting'
	return 'stopped'
}
