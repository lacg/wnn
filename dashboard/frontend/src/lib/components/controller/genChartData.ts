/**
 * Gen-chart data for a controller run: iterations grouped by phased_ga stage
 * (in order of first appearance), as {x: gen, y} points per metric.
 */

import type { Iteration } from '$lib/types'

export interface Point
{
	x: number
	y: number
}

export interface StageSeries
{
	stage: string
	/** err ° (iterations.mean_attitude_error_deg) */
	err: Point[]
	/** stable % (iterations.best_accuracy) */
	stable: Point[]
}

const STAGE_COLORS = ['#3b82f6', '#22c55e', '#eab308', '#ef4444', '#a855f7', '#06b6d4', '#f97316', '#ec4899']

export function stageColor(i: number): string
{
	return STAGE_COLORS[i % STAGE_COLORS.length]
}

function pushIfFinite(points: Point[], x: number, y: number | null | undefined): void
{
	if (y !== null && y !== undefined && Number.isFinite(y)) points.push({ x, y })
}

/** Iterations must be sorted by iteration_num. */
export function groupByStage(iterations: Iteration[]): StageSeries[]
{
	const byStage = new Map<string, StageSeries>()
	for (const it of iterations)
	{
		const stage = it.stage || '(no stage)'
		let s = byStage.get(stage)
		if (!s)
		{
			s = { stage, err: [], stable: [] }
			byStage.set(stage, s)
		}
		pushIfFinite(s.err, it.iteration_num, it.mean_attitude_error_deg)
		pushIfFinite(s.stable, it.iteration_num, it.best_accuracy)
	}
	return [...byStage.values()]
}
