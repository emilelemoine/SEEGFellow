/** What is drawn over a slice: the crosshair. */

import type { SliceScene } from './nv'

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

/** A colour from styles.css. */
export function cssColor(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name)
}

export function drawMarks(canvas: HTMLCanvasElement, scene: SliceScene): void {
  const context = startDrawing(canvas)
  drawCrosshair(context, scene)
}

function drawCrosshair(context: CanvasRenderingContext2D, scene: SliceScene): void {
  const centre = scene.toCanvas(scene.position())
  if (!centre) return
  const { x, y } = centre
  const { clientWidth, clientHeight } = context.canvas
  context.save()
  context.globalAlpha = CROSSHAIR_OPACITY
  context.strokeStyle = cssColor('--selection')
  context.beginPath()
  context.moveTo(0, y)
  context.lineTo(x - CROSSHAIR_GAP_PX, y)
  context.moveTo(x + CROSSHAIR_GAP_PX, y)
  context.lineTo(clientWidth, y)
  context.moveTo(x, 0)
  context.lineTo(x, y - CROSSHAIR_GAP_PX)
  context.moveTo(x, y + CROSSHAIR_GAP_PX)
  context.lineTo(x, clientHeight)
  context.stroke()
  context.restore()
}
