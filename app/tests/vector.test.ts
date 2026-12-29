import { expect, test } from 'vitest'
import { transform } from '../src/renderer/vector'

test('a matrix turns a point, then shifts it', () => {
  const quarterTurnAboutS = [
    [0, -1, 0, 10],
    [1, 0, 0, 20],
    [0, 0, 1, 30],
    [0, 0, 0, 1],
  ]
  expect(transform(quarterTurnAboutS, [1, 2, 3])).toEqual([8, 21, 33])
})
