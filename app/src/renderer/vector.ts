import type { Matrix, Point } from '../shared/protocol'

type Vector = ArrayLike<number>

export function subtract(a: Vector, b: Vector): Point {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

export function cross(a: Vector, b: Vector): Point {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

export function dot(a: Vector, b: Vector): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

export function distance(a: Vector, b: Vector): number {
  return Math.hypot(...subtract(a, b))
}

export function multiply(a: Matrix, b: Matrix): Matrix {
  return a.map((row) =>
    row.map((_, column) => row.reduce((sum, value, k) => sum + value * b[k][column], 0)),
  )
}
