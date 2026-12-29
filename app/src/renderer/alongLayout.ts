/** Where things are in the along-electrode view, in CSS pixels, and back. */

import type { Block } from '../shared/protocol'

export interface Zoom {
  factor: number
  /** Arc length at the left edge of the strips. */
  startMm: number
}

export interface Rect {
  left: number
  top: number
  width: number
  height: number
}

export interface Strip extends Rect {
  axis: 'u' | 'v'
}

export interface AlongLayout {
  strips: [Strip, Strip]
  /** The two cuts across the path. */
  ctSquare: Rect
  t1Square: Rect
  zoom: Zoom
  visibleMm: number
  /** Position of an arc length on both strips. */
  xOf(s: number): number
  sAt(x: number): number
  /** Position of a sideways distance on one strip. */
  yOf(strip: Strip, mm: number): number
  mmAt(strip: Strip, y: number): number
}

/** Room above and below a strip for its ticks and numbers. */
export const TICK_PX = 16
const TICK_BAND_PX = 36
const MARGIN_PX = 16
const NAME_PX = 24
const STRIPS_SHARE = 0.5
const COLUMN_SHARE = 0.36
const MIN_COLUMN_PX = 300
const MAX_COLUMN_PX = 520
const MAX_ZOOM = 12

export interface Size {
  width: number
  height: number
}

/** The right-hand column: the whole head, and the two cuts across the path under it. */
function columnOf({ width, height }: Size): { overview: Rect; squares: [Rect, Rect] } {
  const wanted = Math.min(MAX_COLUMN_PX, Math.max(MIN_COLUMN_PX, width * COLUMN_SHARE))
  const side = (wanted - 2 * MARGIN_PX) / 2
  const left = width - wanted
  const top = height - side - NAME_PX
  const square = (column: number): Rect => ({
    left: left + column * (side + MARGIN_PX),
    top,
    width: side,
    height: side,
  })
  return {
    overview: { left, top: 0, width: wanted, height: top - MARGIN_PX },
    squares: [square(0), square(1)],
  }
}

export function overviewRect(size: Size): Rect {
  return columnOf(size).overview
}

/** Under the strips. */
export function sliceRect(size: Size): Rect {
  const top = size.height * STRIPS_SHARE
  const width = overviewRect(size).left - MARGIN_PX
  return { left: 0, top, width, height: size.height - top }
}

export function layOut(size: Size, block: Block, zoom: Zoom): AlongLayout {
  const rowHeight = (size.height * STRIPS_SHARE) / 2
  const { overview, squares } = columnOf(size)
  const left = MARGIN_PX
  const width = overview.left - 2 * MARGIN_PX

  const lengthMm = block.shape[0] * block.mm_per_px
  const acrossMm = 2 * block.half_width_mm
  const factor = Math.min(MAX_ZOOM, Math.max(1, zoom.factor))
  const pxPerMm = (width / lengthMm) * factor
  const visibleMm = lengthMm / factor
  const lastStart = block.s0_mm + lengthMm - visibleMm
  const startMm = Math.min(lastStart, Math.max(block.s0_mm, zoom.startMm))

  const height = Math.min(pxPerMm * acrossMm, rowHeight - 2 * TICK_BAND_PX)
  const strip = (axis: 'u' | 'v', row: number): Strip => ({
    axis,
    left,
    width,
    height,
    top: row * rowHeight + (rowHeight - height) / 2,
  })
  return {
    strips: [strip('u', 0), strip('v', 1)],
    ctSquare: squares[0],
    t1Square: squares[1],
    zoom: { factor, startMm },
    visibleMm,
    xOf: (s) => left + (s - startMm) * pxPerMm,
    sAt: (x) => startMm + (x - left) / pxPerMm,
    yOf: ({ top }, mm) => top + ((mm + block.half_width_mm) / acrossMm) * height,
    mmAt: ({ top }, y) => ((y - top) / height) * acrossMm - block.half_width_mm,
  }
}

export function contains({ left, top, width, height }: Rect, x: number, y: number): boolean {
  return x >= left && x <= left + width && y >= top && y <= top + height
}
