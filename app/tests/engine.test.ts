import { expect, test } from 'vitest'
import { LineDecoder } from '../src/main/engine'

test('two lines come out of input split mid-line', () => {
  const decoder = new LineDecoder()
  const lines = [...decoder.push('{"id": 1}\n{"i'), ...decoder.push('d": 2}\n{"rest')]
  expect(lines).toEqual(['{"id": 1}', '{"id": 2}'])
})
