// The colour codes of wnn/control_bench/tables/goal_colour.py: "1;38;5;46" = bold, colour 46 of the terminal's 256.
export type Run = { text: string; color?: string; bold: boolean }

const HEX: Record<string, string> = { '46': '#00ff00', '71': '#5faf5f', '220': '#ffd700', '210': '#ff8787', '196': '#ff0000' }

function styleOf(code: string): Omit<Run, 'text'> {
  const at = /38;5;(\d+)/.exec(code)
  return { color: at ? HEX[at[1] ?? ''] : undefined, bold: /^1(;|$)/.test(code) }
}

/** One printed line as runs of one colour each; the text without its codes is unchanged. */
export function runsOf(line: string): Run[] {
  const parts = line.split(/\x1b\[([\d;]*)m/)
  const runs: Run[] = []
  let style: Omit<Run, 'text'> = { bold: false }
  parts.forEach((part, i) => {
    if (i % 2) style = styleOf(part)
    else if (part) runs.push({ text: part, ...style })
  })
  return runs
}
