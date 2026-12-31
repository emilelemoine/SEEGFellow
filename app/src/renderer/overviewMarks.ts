/** The electrodes, their names and the directions, drawn over the head. */

import type { Contact, Electrode, Point } from '../shared/protocol'
import { electrodeColor, labelText } from './electrodes'
import { cssColor, fontOf, LABEL_FONT, startDrawing } from './marks'
import type { HeadScene, ScenePosition } from './nv'
import type { State } from './store'

const CLICK_REACH_PX = 12
const OTHERS_OPACITY = 0.6
const LETTER_OPACITY = 0.8
const LABEL_GAP_PX = 6
const RADIUS_PX = { other: 2.5, inSelected: 4, selected: 5 }
/** How far beside the head the letters are, as a share of its size. */
const LETTER_GAP = 0.06

const DIRECTIONS: { letter: string; axis: 0 | 1 | 2; isHigh: boolean }[] = [
  { letter: 'L', axis: 0, isHigh: false },
  { letter: 'R', axis: 0, isHigh: true },
  { letter: 'P', axis: 1, isHigh: false },
  { letter: 'A', axis: 1, isHigh: true },
  { letter: 'I', axis: 2, isHigh: false },
  { letter: 'S', axis: 2, isHigh: true },
]

export function drawOverview(canvas: HTMLCanvasElement, scene: HeadScene, state: State): void {
  const context = startDrawing(canvas)
  const extent = scene.extent()
  if (!extent) return
  context.font = LABEL_FONT
  drawDirections(context, scene, extent)

  const electrodes = visibleElectrodes(state)
  const isSelected = ({ id }: Electrode) => id === state.electrodeId
  // The selected one last, so no other covers it.
  const inOrder = [...electrodes].sort((a, b) => Number(isSelected(a)) - Number(isSelected(b)))
  for (const electrode of inOrder) {
    drawElectrode(context, scene, electrode, state)
  }
}

/** The contact drawn nearest to a place on the canvas. */
export function contactAt(
  scene: HeadScene,
  state: State,
  x: number,
  y: number,
): { electrode: Electrode; contact: Contact } | null {
  const hits = visibleElectrodes(state)
    .flatMap((electrode) => electrode.contacts.map((contact) => ({ electrode, contact })))
    .map((hit) => {
      const at = scene.toCanvas(hit.contact.position)
      return { ...hit, px: Math.hypot(at.x - x, at.y - y) }
    })
    .filter(({ px }) => px <= CLICK_REACH_PX)
  if (hits.length === 0) return null
  return hits.reduce((best, hit) => (hit.px < best.px ? hit : best))
}

function visibleElectrodes(state: State): Electrode[] {
  return (state.case?.electrodes ?? []).filter(({ id }) => !state.hidden.has(id))
}

function drawElectrode(
  context: CanvasRenderingContext2D,
  scene: HeadScene,
  electrode: Electrode,
  { electrodeId, contactNumber, labels, pointScale, textSize }: State,
): void {
  const places = electrode.contacts.map((contact) => ({
    contact,
    at: scene.toCanvas(contact.position),
  }))
  const isSelected = electrode.id === electrodeId
  const radius = pointScale * (isSelected ? RADIUS_PX.inSelected : RADIUS_PX.other)
  const color = cssColor(electrodeColor(electrode))
  context.save()
  context.globalAlpha = isSelected ? 1 : OTHERS_OPACITY
  context.strokeStyle = color
  context.fillStyle = color
  context.lineWidth = isSelected ? 3 : 1.5
  context.beginPath()
  for (const { at } of places) context.lineTo(at.x, at.y)
  context.stroke()
  context.font = fontOf(textSize)
  for (const { contact, at } of places) {
    drawDot(context, at, radius)
    const text = labelText(electrode, contact, electrode.contacts, labels)
    context.fillText(text, at.x + LABEL_GAP_PX, at.y - LABEL_GAP_PX)
  }

  const selected = places.find(({ contact }) => contact.number === contactNumber)
  if (isSelected && selected) {
    context.fillStyle = cssColor('--text')
    drawDot(context, selected.at, pointScale * RADIUS_PX.selected)
  }
  context.restore()
}

function drawDot(context: CanvasRenderingContext2D, { x, y }: ScenePosition, radius: number): void {
  context.beginPath()
  context.arc(x, y, radius, 0, 2 * Math.PI)
  context.fill()
}

function drawDirections(
  context: CanvasRenderingContext2D,
  scene: HeadScene,
  [low, high]: [Point, Point],
): void {
  context.save()
  context.globalAlpha = LETTER_OPACITY
  context.fillStyle = cssColor('--text')
  context.textAlign = 'center'
  context.textBaseline = 'middle'
  for (const { letter, axis, isHigh } of DIRECTIONS) {
    const place = low.map((value, k) => (value + high[k]) / 2) as Point
    const gap = (high[axis] - low[axis]) * LETTER_GAP
    place[axis] = isHigh ? high[axis] + gap : low[axis] - gap
    const { x, y } = scene.toCanvas(place)
    context.fillText(letter, x, y)
  }
  context.restore()
}
