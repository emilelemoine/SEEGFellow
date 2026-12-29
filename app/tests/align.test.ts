import { expect, test } from 'vitest'
import { shifted, turned } from '../src/renderer/align'
import type { Matrix, Point } from '../src/shared/protocol'

const START: Matrix = [
  [0, -1, 0, 5],
  [1, 0, 0, -3],
  [0, 0, 1, 12],
  [0, 0, 0, 1],
]

function through(matrix: Matrix, point: Point): number[] {
  return matrix.slice(0, 3).map((row) => row[0] * point[0] + row[1] * point[1] + row[2] * point[2] + row[3])
}

test('a turn to the left leaves the crosshair in place and takes right to up', () => {
  const crosshair: Point = [10, 20, 30]
  const inScan: Point = [23, -5, 18] // START takes it to the crosshair
  const rightOfIt: Point = [23, -6, 18] // and this one 1 mm to its right

  const matrix = turned(START, 'coronal', crosshair, 90)

  through(matrix, inScan).forEach((mm, i) => expect(mm).toBeCloseTo(crosshair[i]))
  through(matrix, rightOfIt).forEach((mm, i) => expect(mm).toBeCloseTo([10, 20, 31][i]))
})

test('a shift moves the scan in the plane that is shown', () => {
  expect(through(shifted(START, 'sagittal', 1, -2), [0, 0, 0])).toEqual([5, -2, 10])
})
