import { expect, test } from 'claude-code/testing'

const at = (source: string, isClosed = true) =>
  ({ plugin: 'result-tables', component: 'CodeBlock', surface: 'terminal', requestId: 'm1', props: { language: 'result-table', source, isClosed } }) as const

test('a table is drawn from its file, in its colours, every character kept', async ($, on) => {
  on('fs.read', (_, e) => ({ value: e.path.endsWith('/ctrl_20261230_132000.ansi') ? 'arm    pos m\n\nR3-B   \x1b[1;38;5;46m0.075\x1b[0m │ \x1b[38;5;210m1.62\x1b[0m\n' : '' }))
  const ui = await $.ui.mount(at('ctrl_20261230_132000\n'))
  const green = await ui.find({ type: 'Text', text: /^0\.075$/ })
  expect(green?.text).toBe('0.075')
  expect(green?.props.color).toBe('#00ff00')
  expect((await ui.find({ type: 'Text', text: /^1\.62$/ }))?.props.color).toBe('#ff8787')
  expect((await ui.find({ type: 'Text', text: /^R3-B/ }))?.text).toBe('R3-B   0.075 │ 1.62')
  await ui.unmount()
})

test('a missing table says so', async ($, on) => {
  on('fs.read', () => { throw new Error('ENOENT') })
  const ui = await $.ui.mount(at('ctrl_20261230_000000'))
  expect((await ui.find({ type: 'Text' }))?.text).toMatch(/not found/)
  await ui.unmount()
})

test('a name that is a path is refused', async $ => {
  const ui = await $.ui.mount(at('../../secret'))
  expect((await ui.find({ type: 'Text' }))?.text).toMatch(/not a table name/)
  await ui.unmount()
})
