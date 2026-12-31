/** What is drawn over each slice: the crosshair, the contacts near the slice and their labels. */

import type { Electrode } from '../shared/protocol'
import { contains, type Rect } from './alongLayout'
import { electrodeColor, labelText } from './electrodes'
import type { CanvasPosition, SliceScene } from './nv'
import type { Plane } from './planes'
import type { Placing, State } from './store'

/** NiiVue could clip contacts itself, but around a flat plane: a tilted scan's slice is not. */
const SLICE_REACH_MM = 1.5
const RING_RADIUS_MM = 1.4
const MIN_RING_RADIUS_PX = 5
const LABEL_GAP_PX = 4
const DASH = [3, 3]
/** Of an end that lies in front of the slice or behind it. */
const FAR_END_OPACITY = 0.45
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
  if (state.placing) drawPlacing(context, scene, plane, state.placing)
  if (!state.showMarks) return
  for (const electrode of state.case?.electrodes ?? []) {
    if (!state.hidden.has(electrode.id)) drawElectrode(context, scene, plane, rect, electrode, state)
  }
}

function drawElectrode(
  context: CanvasRenderingContext2D,
  scene: SliceScene,
  plane: Plane,
  rect: Rect,
  electrode: Electrode,
  { electrodeId, contactNumber, labels }: State,
): void {
  const color = cssColor(electrodeColor(electrode))
  context.strokeStyle = color
  context.fillStyle = color
  const rings = electrode.contacts.flatMap((contact) => {
    const at = scene.toCanvas(contact.position, plane)
    return at && at.distanceMm <= SLICE_REACH_MM ? [{ contact, at }] : []
  })
  const inView = rings.filter(({ at }) => contains(rect, at.x, at.y)).map(({ contact }) => contact)
  for (const { contact, at } of rings) {
    const isSelected = electrode.id === electrodeId && contact.number === contactNumber
    const radius = Math.max(MIN_RING_RADIUS_PX, RING_RADIUS_MM * at.pxPerMm)
    context.lineWidth = isSelected ? 3 : 1.5
    context.setLineDash(contact.source === 'estimated' ? DASH : [])
    context.beginPath()
    context.arc(at.x, at.y, radius, 0, 2 * Math.PI)
    context.stroke()
    context.font = LABEL_FONT
    const text = labelText(electrode, contact, inView, labels)
    context.fillText(text, at.x + radius + LABEL_GAP_PX, at.y - radius)
  }
}

/** Both ends and the line between them, also where they are not in the slice. */
function drawPlacing(
  context: CanvasRenderingContext2D,
  scene: SliceScene,
  plane: Plane,
  { ends, active }: Placing,
): void {
  const target = ends.target && scene.toCanvas(ends.target, plane)
  const entry = ends.entry && scene.toCanvas(ends.entry, plane)
  context.save()
  if (target && entry) {
    context.globalAlpha = FAR_END_OPACITY
    context.strokeStyle = cssColor('--text')
    context.lineWidth = 1
    context.setLineDash(DASH)
    context.beginPath()
    context.moveTo(target.x, target.y)
    context.lineTo(entry.x, entry.y)
    context.stroke()
    context.setLineDash([])
  }
  for (const [end, at] of [['target', target], ['entry', entry]] as const) {
    if (!at) continue
    context.globalAlpha = at.distanceMm <= SLICE_REACH_MM ? 1 : FAR_END_OPACITY
    drawEnd(context, at, cssColor(end === active ? '--selection' : '--text'))
  }
  context.restore()
}

function drawEnd(context: CanvasRenderingContext2D, { x, y }: CanvasPosition, color: string): void {
  context.strokeStyle = color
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
