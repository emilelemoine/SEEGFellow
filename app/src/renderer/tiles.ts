/** Which slices are shown, and where, as shares of the view. */

import type { Rect, Size } from './alongLayout'
import type { Plane } from './planes'

export interface Tile {
  plane: Plane
  position: [left: number, top: number, width: number, height: number]
}

const HALF = 0.5

/** The upper right quarter is left to the whole head. */
export const FOUR_TILES: Tile[] = [
  { plane: 'axial', position: [0, 0, HALF, HALF] },
  { plane: 'coronal', position: [0, HALF, HALF, HALF] },
  { plane: 'sagittal', position: [HALF, HALF, HALF, HALF] },
]

export function headQuarter({ width, height }: Size): Rect {
  return { left: width * HALF, top: 0, width: width * HALF, height: height * HALF }
}

export function wholeTile(plane: Plane): Tile {
  return { plane, position: [0, 0, 1, 1] }
}
