import { expect, test } from 'vitest'
import { crossSection, stripOf, toBlock, toWorld } from '../src/renderer/block'
import type { Frame } from '../src/shared/protocol'

const RADIUS_MM = 100

/** Frames every 1 mm along a circle, so `u` turns with the path and `v` does not. */
const bent: Frame[] = Array.from({ length: 61 }, (_, i) => {
  const angle = i / RADIUS_MM
  return {
    s_mm: i - 10,
    p: [RADIUS_MM * Math.sin(angle), 20, RADIUS_MM * Math.cos(angle)],
    u: [Math.sin(angle), 0, Math.cos(angle)],
    v: [0, 1, 0],
  }
})

test.each([
  { s: 0.37, u: 1.5, v: -2.2 },
  { s: 22.81, u: -6.4, v: 7.1 },
  { s: 49.6, u: 3, v: 0 },
])('block coordinates come back from T1 space: %o', (start) => {
  const back = toBlock(bent, toWorld(bent, start))
  for (const axis of ['s', 'u', 'v'] as const) {
    expect(Math.abs(back[axis] - start[axis])).toBeLessThan(0.01)
  }
})

test('a point deeper than the block is placed at its start', () => {
  const deeper = toWorld(bent, { s: -12, u: 1, v: 2 })
  expect(toBlock(bent, deeper).s).toBe(-10)
})

test('one bright voxel shows at its own place in both strips and in the cut across', () => {
  const block = { shape: [6, 21, 21] as [number, number, number], mm_per_px: 0.2, s0_mm: -1 }
  const data = new Int16Array(6 * 21 * 21)
  const [s, u, v] = [4, 12, 8]
  data[(s * 21 + u) * 21 + v] = 3000

  expect(stripOf(data, block, 'u').values.indexOf(3000)).toBe(u * 6 + s)
  expect(stripOf(data, block, 'v').values.indexOf(3000)).toBe(v * 6 + s)
  expect(crossSection(data, block, -1 + s * 0.2).values.indexOf(3000)).toBe(u * 21 + v)
})
