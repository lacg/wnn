import type { Register } from 'claude-code'

import { runsOf } from './ansi'

const SHOWN = '/Users/lacg/wnn/logs/controller/tick/shown'

export const register: Register = on => {
  on('ui.render', { component: 'CodeBlock', props: { language: 'result-table' } }, async ($, e) => {
    const { Box, Text } = $.ui.resolve(e)
    if (!e.props.isClosed) return <Box />
    const name = e.props.source.trim()
    if (!/^[a-z]+_\d{8}_\d{6}$/.test(name)) return <Text color="error">not a table name: {name}</Text>
    let text: string
    try {
      text = await $.fs.read(`${SHOWN}/${name}.ansi`)
    } catch {
      return <Text color="error">table {name} was not found in {SHOWN}</Text>
    }

    return (
      <Box flexDirection="column" overflowX="scroll">
        {text.replace(/\n+$/, '').split('\n').map(line => (
          <Text wrap="truncate">
            {line === '' ? ' ' : runsOf(line).map(r => <Text color={r.color} bold={r.bold}>{r.text}</Text>)}
          </Text>
        ))}
      </Box>
    )
  })
}
