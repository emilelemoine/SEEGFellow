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
const SQUARE_SHARE = 0.22
const MIN_SQUARE_PX = 160
const MAX_SQUARE_PX = 300
const MAX_ZOOM = 12

export function layOut(size: { width: number; height: number }, block: Block, zoom: Zoom): AlongLayout {
  const rowHeight = size.height / 2
  const wanted = Math.min(MAX_SQUARE_PX, Math.max(MIN_SQUARE_PX, size.width * SQUARE_SHARE))
  const square = Math.min(wanted, rowHeight - 2 * TICK_BAND_PX)
  const squareLeft = size.width - square - MARGIN_PX
  const left = MARGIN_PX
  const width = squareLeft - 2 * MARGIN_PX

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
  const squareAt = (row: number): Rect => ({
    left: squareLeft,
    width: square,
    height: square,
    top: row * rowHeight + (rowHeight - square) / 2,
  })
  return {
    strips: [strip('u', 0), strip('v', 1)],
    ctSquare: squareAt(0),
    t1Square: squareAt(1),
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
