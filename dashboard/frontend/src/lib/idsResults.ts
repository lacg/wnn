/**
 * The IDS reporting cell of a flow: TEST partition, final test point of the last phase (GA), genome best_f1,
 * threshold margin_val_cal. The same cell as scripts/ids_*_tick_table.py.
 */
import { apiGet } from '$lib/api'

export interface IdsCell
{
	f1: number
	fpr: number
	acc: number
}

interface TestSummaryRow
{
	experiment_id: number
	test_point: string
	genome_type: string
	threshold_metadata?: Record<string, IdsCell | undefined> | null
}

const METRICS: (keyof IdsCell)[] = ['f1', 'fpr', 'acc']

export async function loadIdsCell(flowId: number): Promise<IdsCell | null>
{
	const rows = await apiGet<TestSummaryRow[]>(`/api/flows/${flowId}/test-summaries`)
	const mine = (Array.isArray(rows) ? rows : []).filter((r) => r.test_point === 'final' && r.genome_type === 'best_f1')
	const last = mine.sort((a, b) => b.experiment_id - a.experiment_id)[0]
	return last?.threshold_metadata?.margin_val_cal ?? null
}

/** 'mean ± SD' in percent over the seeds (sample SD; the value alone for one seed). */
export function meanSd(cells: IdsCell[], metric: keyof IdsCell): string
{
	const v = cells.map((c) => 100 * c[metric])
	if (v.length === 0) return '-'
	const mean = v.reduce((a, x) => a + x, 0) / v.length
	if (v.length === 1) return mean.toFixed(2)
	const sd = Math.sqrt(v.reduce((a, x) => a + (x - mean) ** 2, 0) / (v.length - 1))
	return `${mean.toFixed(2)} ± ${sd.toFixed(2)}`
}

export { METRICS as IDS_METRICS }
