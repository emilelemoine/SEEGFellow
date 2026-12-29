/** Every NiiVue call lives here. */

import { DRAG_MODE, NVImage, Niivue, SLICE_TYPE } from '@niivue/niivue'
import type { Matrix, Point, Scan } from '../shared/protocol'

export type Plane = 'axial' | 'coronal' | 'sagittal'

export interface CanvasPosition {
  x: number
  y: number
  /** From the slice plane that is shown. */
  distanceMm: number
  pxPerMm: number
}

const SLICE_TYPES = {
  axial: SLICE_TYPE.AXIAL,
  coronal: SLICE_TYPE.CORONAL,
  sagittal: SLICE_TYPE.SAGITTAL,
}

/** World axes shown to the right and up, and the one through the slice. */
const AXES = {
  axial: { right: 0, up: 1, through: 2 },
  coronal: { right: 0, up: 2, through: 1 },
  sagittal: { right: 1, up: 2, through: 0 },
}

/** Dark enough to tell contacts apart, bright enough to see the skull. */
const CT_WINDOW_HU = { cal_min: -200, cal_max: 3000 }

const WHEEL_PX_PER_SLICE = 16
const WHEEL_PAUSE_MS = 200
const ZOOM_PER_WHEEL_PX = 0.005
const MIN_ZOOM = 1
const MAX_ZOOM = 20

/** NiiVue with its keys, wheel and double-click replaced by ours. */
class SliceNiivue extends Niivue {
  onDrawn = (): void => {}
  onWheel = (_: WheelEvent): void => {}

  override drawScene(): string | void {
    const result = super.drawScene()
    this.onDrawn()
    return result
  }

  override wheelListener(event: WheelEvent): void {
    event.preventDefault()
    this.onWheel(event)
  }

  override keyDownListener(): void {}
  override keyUpListener(): void {}
  override resetBriCon(): void {}
}

/** One canvas that shows a slice of one scan, with a second scan laid over it. */
export class SliceScene {
  private readonly nv: SliceNiivue
  private readonly images = new Map<string, Promise<NVImage>>()
  private plane: Plane = 'axial'
  private wheel = { travelled: 0, at: 0 }
  private latestShow = 0

  constructor(onMoved: (position: Point) => void, onDrawn: () => void) {
    this.nv = new SliceNiivue({
      dragAndDropEnabled: false,
      isColorbar: false,
      isOrientCube: false,
      isRuler: false,
      show3Dcrosshair: false,
      backColor: [0, 0, 0, 1],
      isSliceMM: true,
      isRadiologicalConvention: false,
      logLevel: 'error',
      loadingText: '',
      isOrientationTextVisible: true,
      showAllOrientationMarkers: true,
      crosshairWidth: 0, // ours is drawn over the canvas: thin, with an open centre
      mouseEventConfig: {
        leftButton: { primary: DRAG_MODE.crosshair, withShift: DRAG_MODE.crosshair },
        rightButton: DRAG_MODE.windowing,
        centerButton: DRAG_MODE.pan,
      },
    })
    this.nv.onLocationChange = () => onMoved(this.position())
    this.nv.onDrawn = onDrawn
    this.nv.onWheel = (event) => this.scroll(event)
  }

  async attach(canvas: HTMLCanvasElement): Promise<void> {
    await this.nv.attachToCanvas(canvas)
    this.nv.setSliceType(SLICE_TYPES[this.plane])
  }

  dispose(): void {
    const { gl } = this.nv
    this.nv.cleanup()
    gl.getExtension('WEBGL_lose_context')?.loseContext()
  }

  /** NiiVue reslices every scan to the grid of the first one, so `base` keeps its own. */
  async show(base: Scan, overlay: Scan | null, overlayOpacity: number): Promise<void> {
    const request = ++this.latestShow
    const scans = overlay ? [base, overlay] : [base]
    const images = await Promise.all(scans.map((scan) => this.image(scan)))
    if (request !== this.latestShow) return

    const position = this.nv.volumes.length > 0 ? this.position() : null
    images.forEach((image, i) => {
      image.setAffine(multiply(scans[i].to_t1, image.originalAffine!))
      image.opacity = i === 0 ? 1 : overlayOpacity
    })
    this.nv.volumes = images
    this.nv.setVolume(images[0], 0)
    if (position) this.setCrosshair(position)
    this.nv.drawScene()
    this.nv.createOnLocationChange()
  }

  setPlane(plane: Plane): void {
    this.plane = plane
    this.nv.setSliceType(SLICE_TYPES[plane])
  }

  /** The point under the crosshair, in mm. */
  position(): Point {
    const mm = this.nv.frac2mm(this.nv.scene.crosshairPos)
    return [mm[0], mm[1], mm[2]]
  }

  /** Shows the slice through `point`; in a zoomed view, brings it to the middle. */
  centreOn(point: Point): void {
    if (this.nv.volumes.length === 0) return
    this.setCrosshair(point)
    const pan = this.nv.scene.pan2Dxyzmm
    const zoom = pan[3]
    if (zoom > MIN_ZOOM) {
      const [low, high] = this.nv.sceneExtentsMinMax(true)
      for (const axis of [0, 1, 2]) {
        pan[axis] = (low[axis] + high[axis]) / 2 - zoom * point[axis]
      }
    }
    this.nv.drawScene()
    this.nv.createOnLocationChange()
  }

  /** Where the slice comes nearest to a point, in CSS pixels from the top left corner. */
  toCanvas(point: Point): CanvasPosition | null {
    const tile = this.nv.screenSlices[0]
    if (!tile || this.nv.volumes.length === 0) return null
    const { right, up } = AXES[this.plane]
    const [left, top, width, height] = tile.leftTopWidthHeight
    const ratio = window.devicePixelRatio
    const nearest = this.nearestOnSlice(point)
    const across = (nearest[right] - tile.leftTopMM[0]) / tile.fovMM[0]
    const upward = (nearest[up] - tile.leftTopMM[1]) / tile.fovMM[1]
    return {
      x: (left + across * width) / ratio,
      y: (top + (1 - upward) * height) / ratio,
      distanceMm: Math.hypot(...subtract(point, nearest)),
      pxPerMm: Math.abs(width / tile.fovMM[0]) / ratio,
    }
  }

  /** NiiVue cuts along the scan's voxel planes, which are tilted when the scan is. */
  private nearestOnSlice(point: Point): Point {
    const { nv } = this
    const { through } = AXES[this.plane]
    const onSlice = nv.mm2frac(point)
    onSlice[through] = nv.scene.crosshairPos[through]
    const origin = nv.frac2mm(onSlice)
    const [a, b] = [1, 2].map((next) => {
      const moved = Float32Array.from(onSlice)
      moved[(through + next) % 3] += 1
      return subtract(nv.frac2mm([moved[0], moved[1], moved[2]]), origin)
    })
    const normal = cross(a, b)
    const steps = dot(subtract(point, origin), normal) / dot(normal, normal)
    return subtract(point, [steps * normal[0], steps * normal[1], steps * normal[2]])
  }

  private image(scan: Scan): Promise<NVImage> {
    const known = this.images.get(scan.file)
    if (known) return known
    const url = `case://case/${scan.file}`
    const image = NVImage.loadFromUrl({ url, ...(scan.kind === 'ct' ? CT_WINDOW_HU : {}) })
    this.images.set(scan.file, image)
    return image
  }

  private setCrosshair(point: Point): void {
    this.nv.scene.crosshairPos = this.nv.mm2frac(point)
  }

  private scroll(event: WheelEvent): void {
    if (this.nv.volumes.length === 0) return
    if (event.ctrlKey || event.metaKey) this.zoomAt(event)
    else this.scrollSlices(event)
  }

  /** A turn of a mouse wheel moves at least one slice; a trackpad moves by distance. */
  private scrollSlices({ deltaY, timeStamp }: WheelEvent): void {
    const isNewTurn = timeStamp - this.wheel.at > WHEEL_PAUSE_MS
    const start = isNewTurn ? Math.sign(deltaY) * WHEEL_PX_PER_SLICE : this.wheel.travelled
    const travelled = start + (isNewTurn ? 0 : deltaY)
    const slices = Math.trunc(travelled / WHEEL_PX_PER_SLICE)
    this.wheel = { travelled: travelled - slices * WHEEL_PX_PER_SLICE, at: timeStamp }
    const move: Point = [0, 0, 0]
    move[AXES[this.plane].through] = -slices
    if (slices !== 0) this.nv.moveCrosshairInVox(...move)
  }

  /** Keeps the point under the pointer in place. */
  private zoomAt({ deltaY, offsetX, offsetY }: WheelEvent): void {
    const tile = this.nv.screenSlices[0]
    if (!tile) return
    const { right, up } = AXES[this.plane]
    const [left, top, width, height] = tile.leftTopWidthHeight
    const ratio = window.devicePixelRatio
    const fixed = this.position()
    fixed[right] = tile.leftTopMM[0] + ((offsetX * ratio - left) / width) * tile.fovMM[0]
    fixed[up] = tile.leftTopMM[1] + (1 - (offsetY * ratio - top) / height) * tile.fovMM[1]

    const pan = this.nv.scene.pan2Dxyzmm
    const wanted = pan[3] * Math.exp(-deltaY * ZOOM_PER_WHEEL_PX)
    const zoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, wanted))
    const shift = pan[3] - zoom
    this.nv.setPan2Dxyzmm([
      pan[0] + shift * fixed[0],
      pan[1] + shift * fixed[1],
      pan[2] + shift * fixed[2],
      zoom,
    ])
  }
}

function multiply(a: Matrix, b: Matrix): Matrix {
  return a.map((row) =>
    row.map((_, column) => row.reduce((sum, value, k) => sum + value * b[k][column], 0)),
  )
}

type Vector = ArrayLike<number>

function subtract(a: Vector, b: Vector): Point {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

function cross(a: Vector, b: Vector): Point {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

function dot(a: Vector, b: Vector): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
