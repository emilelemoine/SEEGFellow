/** What is drawn over each slice: the crosshair, the contacts near the slice and their labels. */

import type { Electrode } from '../shared/protocol'
import type { Rect } from './alongLayout'
import { electrodeColor, labelText } from './electrodes'
import type { CanvasPosition, SliceScene } from './nv'
import type { Plane } from './planes'
import type { State } from './store'

/** NiiVue could clip contacts itself, but around a flat plane: a tilted scan's slice is not. */
const SLICE_REACH_MM = 1.5
const RING_RADIUS_MM = 1.4
const MIN_RING_RADIUS_PX = 5
const LABEL_GAP_PX = 4
const DASH = [3, 3]
export const LABEL_FONT = fontOf(12)

const CROSSHAIR_GAP_PX = 12
const CROSSHAIR_OPACITY = 0.7

/** A canvas the size of its element, cleared, with CSS pixels as its unit. */
export function startDrawing(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const ratio = window.devicePixelRatio
  const { clientWidth, clientHeight } = canvas
  canvas.width = clientWidth * ratio
  canvas.height = clientHeight * ratio
  const context = canvas.getContext('2d')!
  context.scale(ratio, ratio)
  return context
}

export function fontOf(sizePx: number): string {
  return `${sizePx}px system-ui`
}

/** A colour from styles.css. */
export function cssColor(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name)
}

export function drawMarks(canvas: HTMLCanvasElement, scene: SliceScene, state: State): void {
  const context = startDrawing(canvas)
  for (const plane of scene.planes) {
    const rect = scene.rectOf(plane)
    if (!rect) continue
    context.save()
    context.beginPath()
    context.rect(rect.left, rect.top, rect.width, rect.height)
    context.clip()
    drawSliceMarks(context, scene, plane, rect, state)
    context.restore()
  }
}

function drawSliceMarks(
  context: CanvasRenderingContext2D,
  scene: SliceScene,
  plane: Plane,
  rect: Rect,
  state: State,
): void {
  drawCrosshair(context, scene.toCanvas(scene.position(), plane), rect)
  const target = state.newTarget && scene.toCanvas(state.newTarget, plane)
  if (target && target.distanceMm <= SLICE_REACH_MM) drawTarget(context, target)
  if (!state.showMarks) return
  for (const electrode of state.case?.electrodes ?? []) {
    if (!state.hidden.has(electrode.id)) drawElectrode(context, scene, plane, electrode, state)
  }
}

function drawElectrode(
  context: CanvasRenderingContext2D,
  scene: SliceScene,
  plane: Plane,
  electrode: Electrode,
  { electrodeId, contactNumber, labels }: State,
): void {
  const color = cssColor(electrodeColor(electrode))
  context.strokeStyle = color
  context.fillStyle = color
  for (const contact of electrode.contacts) {
    const at = scene.toCanvas(contact.position, plane)
    if (!at || at.distanceMm > SLICE_REACH_MM) continue
    const isSelected = electrode.id === electrodeId && contact.number === contactNumber
    const radius = Math.max(MIN_RING_RADIUS_PX, RING_RADIUS_MM * at.pxPerMm)
    context.lineWidth = isSelected ? 3 : 1.5
    context.setLineDash(contact.source === 'estimated' ? DASH : [])
    context.beginPath()
    context.arc(at.x, at.y, radius, 0, 2 * Math.PI)
    context.stroke()
    context.font = LABEL_FONT
    const text = labelText(electrode, contact, labels)
    context.fillText(text, at.x + radius + LABEL_GAP_PX, at.y - radius)
  }
}

function drawTarget(context: CanvasRenderingContext2D, { x, y }: CanvasPosition): void {
  context.strokeStyle = cssColor('--text')
  context.lineWidth = 1.5
  context.beginPath()
  context.moveTo(x - MIN_RING_RADIUS_PX, y - MIN_RING_RADIUS_PX)
  context.lineTo(x + MIN_RING_RADIUS_PX, y + MIN_RING_RADIUS_PX)
  context.moveTo(x + MIN_RING_RADIUS_PX, y - MIN_RING_RADIUS_PX)
  context.lineTo(x - MIN_RING_RADIUS_PX, y + MIN_RING_RADIUS_PX)
  context.stroke()
}

function drawCrosshair(
  context: CanvasRenderingContext2D,
  centre: CanvasPosition | null,
  { left, top, width, height }: Rect,
): void {
  if (!centre) return
  const { x, y } = centre
  context.save()
  context.globalAlpha = CROSSHAIR_OPACITY
  context.strokeStyle = cssColor('--selection')
  context.beginPath()
  context.moveTo(left, y)
  context.lineTo(x - CROSSHAIR_GAP_PX, y)
  context.moveTo(x + CROSSHAIR_GAP_PX, y)
  context.lineTo(left + width, y)
  context.moveTo(x, top)
  context.lineTo(x, y - CROSSHAIR_GAP_PX)
  context.moveTo(x, y + CROSSHAIR_GAP_PX)
  context.lineTo(x, top + height)
  context.stroke()
  context.restore()
}
