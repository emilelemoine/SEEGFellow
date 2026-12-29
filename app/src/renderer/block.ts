/** The block straightened along an electrode: its coordinates, projections and grey values. */

import type { Block, Frame, Point } from '../shared/protocol'
import { cross, distance, dot, subtract } from './vector'

/** Along the path, and to its two sides, in mm. */
export interface BlockPoint {
  s: number
  u: number
  v: number
}

export interface GreyWindow {
  low: number
  high: number
}

/** Rows of values, `width` to a row. */
export interface Plane2D {
  values: Int16Array
  width: number
  height: number
}

/** A bent shaft leaves the middle of the block, so the strips look through this much of it. */
const STRIP_THICKNESS_MM = 2
const BISECTIONS = 40

type Geometry = Pick<Block, 'shape' | 'mm_per_px' | 's0_mm'>

/** The frame at `s`, between its two neighbours; the first and last go on in a straight line. */
export function frameAt(frames: Frame[], s: number): Frame {
  const after = frames.findIndex((frame) => frame.s_mm > s)
  const i = after === -1 ? frames.length - 2 : Math.max(0, after - 1)
  const [a, b] = [frames[i], frames[i + 1]]
  const t = (s - a.s_mm) / (b.s_mm - a.s_mm)
  const mix = (from: Point, to: Point) =>
    from.map((value, k) => value + t * (to[k] - value)) as Point
  return { s_mm: s, p: mix(a.p, b.p), u: mix(a.u, b.u), v: mix(a.v, b.v) }
}

export function toWorld(frames: Frame[], { s, u, v }: BlockPoint): Point {
  const frame = frameAt(frames, s)
  return frame.p.map((value, k) => value + u * frame.u[k] + v * frame.v[k]) as Point
}

/** Finds the frame whose plane holds the point: the nearest of several, or else the end. */
export function toBlock(frames: Frame[], point: Point): BlockPoint {
  const ahead = (frame: Frame) => dot(subtract(point, frame.p), cross(frame.u, frame.v))
  const sides = frames.map(ahead)
  const segments = frames
    .slice(1)
    .map((_, i) => i)
    .filter((i) => sides[i] * sides[i + 1] <= 0)
  if (segments.length === 0) {
    const last = frames.at(-1)!
    const end = distance(point, frames[0].p) < distance(point, last.p) ? frames[0] : last
    return { s: end.s_mm, ...sideways(end, subtract(point, end.p)) }
  }
  const segment = segments.reduce((best, i) =>
    distance(point, frames[i].p) < distance(point, frames[best].p) ? i : best,
  )

  let [low, high] = [frames[segment].s_mm, frames[segment + 1].s_mm]
  for (let i = 0; i < BISECTIONS; i++) {
    const middle = (low + high) / 2
    if (ahead(frameAt(frames, middle)) * sides[segment] > 0) low = middle
    else high = middle
  }
  const frame = frameAt(frames, low)
  return { s: low, ...sideways(frame, subtract(point, frame.p)) }
}

/** Interpolated `u` and `v` are not quite unit or square to each other. */
function sideways({ u, v }: Frame, offset: Point): { u: number; v: number } {
  const [uu, uv, vv] = [dot(u, u), dot(u, v), dot(v, v)]
  const [ou, ov] = [dot(offset, u), dot(offset, v)]
  const determinant = uu * vv - uv * uv
  return { u: (ou * vv - ov * uv) / determinant, v: (ov * uu - ou * uv) / determinant }
}

/** The brightest value through the middle 2 mm: `s` to the right, `axis` down. */
export function stripOf(data: Int16Array, block: Geometry, axis: 'u' | 'v'): Plane2D {
  const [ns, nu, nv] = block.shape
  const [height, depth] = axis === 'u' ? [nu, nv] : [nv, nu]
  const middle = (depth - 1) / 2
  const reach = STRIP_THICKNESS_MM / 2 / block.mm_per_px
  const values = new Int16Array(ns * height).fill(-32768)
  for (let s = 0; s < ns; s++) {
    for (let row = 0; row < height; row++) {
      const at = row * ns + s
      for (let d = Math.ceil(middle - reach); d <= middle + reach; d++) {
        const [u, v] = axis === 'u' ? [row, d] : [d, row]
        values[at] = Math.max(values[at], data[(s * nu + u) * nv + v])
      }
    }
  }
  return { values, width: ns, height }
}

/** The cut across the path at `s`: `v` to the right, `u` down. */
export function crossSection(data: Int16Array, block: Geometry, s: number): Plane2D {
  const [ns, nu, nv] = block.shape
  const nearest = Math.round((s - block.s0_mm) / block.mm_per_px)
  const index = Math.min(ns - 1, Math.max(0, nearest))
  const start = index * nu * nv
  return { values: data.subarray(start, start + nu * nv), width: nv, height: nu }
}

/** Grey pixels, four bytes each. */
export function toGrey({ values }: Plane2D, { low, high }: GreyWindow): Uint8ClampedArray<ArrayBuffer> {
  const pixels = new Uint8ClampedArray(values.length * 4)
  for (let i = 0; i < values.length; i++) {
    const grey = (255 * (values[i] - low)) / (high - low)
    pixels[4 * i] = pixels[4 * i + 1] = pixels[4 * i + 2] = grey
    pixels[4 * i + 3] = 255
  }
  return pixels
}

/** Pixels of one colour, the more opaque the brighter the value. */
export function toTint(
  { values }: Plane2D,
  { low, high }: GreyWindow,
  [red, green, blue]: Point,
  opacity: number,
): Uint8ClampedArray<ArrayBuffer> {
  const pixels = new Uint8ClampedArray(values.length * 4)
  for (let i = 0; i < values.length; i++) {
    const share = Math.min(1, Math.max(0, (values[i] - low) / (high - low)))
    pixels[4 * i] = red
    pixels[4 * i + 1] = green
    pixels[4 * i + 2] = blue
    pixels[4 * i + 3] = 255 * opacity * share
  }
  return pixels
}
