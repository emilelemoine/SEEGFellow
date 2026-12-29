/** Small moves of a scan in T1 space, as seen in one plane. */

import type { Matrix, Point } from '../shared/protocol'
import { AXES, type Plane } from './planes'
import { multiply } from './vector'

const IDENTITY: Matrix = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
]

/** The scan's matrix after a move to the right and up on the screen. */
export function shifted(matrix: Matrix, plane: Plane, rightMm: number, upMm: number): Matrix {
  const move = IDENTITY.map((row) => [...row])
  move[AXES[plane].right][3] = rightMm
  move[AXES[plane].up][3] = upMm
  return multiply(move, matrix)
}

/** The scan's matrix after a turn about `centre`, to the left on the screen when positive. */
export function turned(matrix: Matrix, plane: Plane, centre: Point, degrees: number): Matrix {
  const { right, up } = AXES[plane]
  const angle = (degrees * Math.PI) / 180
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)]
  const turn = IDENTITY.map((row) => [...row])
  turn[right][right] = turn[up][up] = cos
  turn[right][up] = -sin
  turn[up][right] = sin
  turn[right][3] = centre[right] - cos * centre[right] + sin * centre[up]
  turn[up][3] = centre[up] - sin * centre[right] - cos * centre[up]
  return multiply(turn, matrix)
}
