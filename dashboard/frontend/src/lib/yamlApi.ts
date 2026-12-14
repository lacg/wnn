/**
 * The ONE YAML codec of the dashboard frontend (WNN-13, NO JSON — YAML ONLY).
 *
 * Our dashboard API and WebSocket speak YAML both ways (`application/yaml`).
 * Every request body, response body, WS frame and embedded document string
 * (e.g. `tiers_json`) goes through here. Legacy JSON text is a subset of YAML,
 * so `parseYaml` also reads rows the DB migration has not converted yet.
 *
 * CORE_SCHEMA (YAML 1.2 core): no timestamp resolution, so date strings stay
 * strings exactly as they did under JSON.parse.
 */
import * as jsyaml from 'js-yaml'
import { load, dump, CORE_SCHEMA, Type } from 'js-yaml'

export const YAML_CONTENT_TYPE = 'application/yaml'

/** Headers for a request that carries a YAML body. */
export const YAML_HEADERS: Record<string, string> = {
	'Content-Type': YAML_CONTENT_TYPE,
	'Accept': YAML_CONTENT_TYPE,
}

/**
 * js-yaml's stock float representer writes 1e-7 as `1.e-7`. Emit the
 * ECMAScript shortest round-trip text instead (`1e-7`, `0.1`), which every
 * reader on the other side (serde_norway, PyYAML ResearchLoader) parses
 * bit-exactly; non-finite values use the YAML spellings.
 */
const stockFloat = (jsyaml as unknown as { types: { float: Type } }).types.float

function representFloat(data: object): string
{
	const n = data as unknown as number
	if (Number.isNaN(n)) return '.nan'
	if (n === Infinity) return '.inf'
	if (n === -Infinity) return '-.inf'
	if (Object.is(n, -0)) return '-0.0'
	return String(n)
}

const roundTripFloat = new Type('tag:yaml.org,2002:float', {
	kind: 'scalar',
	resolve: stockFloat.resolve,
	construct: stockFloat.construct,
	predicate: stockFloat.predicate as (data: object) => boolean,
	represent: representFloat,
})

const DUMP_SCHEMA = CORE_SCHEMA.extend({ implicit: [roundTripFloat] })

/** Parse one YAML (or legacy JSON) document. Empty text parses to null. */
export function parseYaml<T = unknown>(text: string): T
{
	return (load(text, { schema: CORE_SCHEMA }) ?? null) as T
}

/** Serialize one value as a YAML document (no anchors, no line folding). */
export function dumpYaml(value: unknown): string
{
	return dump(value, { schema: DUMP_SCHEMA, noRefs: true, lineWidth: -1 })
}

/** Read a fetch Response body as YAML (replaces the old `res.json()`). */
export async function readYaml<T = any>(res: Response): Promise<T>
{
	return parseYaml<T>(await res.text())
}
