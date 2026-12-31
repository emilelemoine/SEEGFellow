/** Every NiiVue call lives here. */

import { DRAG_MODE, NVImage, NVMesh, Niivue, SLICE_TYPE } from '@niivue/niivue'
import type { Matrix, Point, Scan, Surfaces } from '../shared/protocol'
import { contains, type Rect } from './alongLayout'
import { readCaseFile } from './caseFiles'
import { fileName } from './files'
import { AXES, type Plane } from './planes'
import { type Tile, wholeTile } from './tiles'
import { cross, distance, dot, multiply, subtract, transform } from './vector'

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

/** Dark enough to tell contacts apart, bright enough to see the skull. */
const CT_WINDOW_HU = { cal_min: -200, cal_max: 3000 }

const WHEEL_PX_PER_SLICE = 16
const WHEEL_PAUSE_MS = 200
const ZOOM_PER_WHEEL_PX = 0.005
const MIN_ZOOM = 1
const MAX_ZOOM = 20

/**
 * NiiVue with its keys, wheel and double-click replaced by ours.
 * It ignores a `mouseEventConfig` given at the start; that goes through `setMouseEventConfig`.
 */
class OurNiivue extends Niivue {
  onDrawn = (): void => {}
  onWheel = (_: WheelEvent): void => {}
  private tileAspect = 1

  override drawScene(): string | void {
    const result = super.drawScene()
    this.onDrawn()
    return result
  }

  override wheelListener(event: WheelEvent): void {
    event.preventDefault()
    this.onWheel(event)
  }

  /** NiiVue would keep a zoomed slice inside the outline it has unzoomed; ours fills its tile. */
  override draw2D(tile: number[], sliceType: SLICE_TYPE, customMM?: number): void {
    const [, , width, height] = tile
    this.tileAspect = width / height
    super.draw2D(tile, sliceType, customMM)
  }

  override screenFieldOfViewExtendedMM(sliceType?: number) {
    const view = super.screenFieldOfViewExtendedMM(sliceType)
    const [width, height] = view.fovMM
    const wanted = [
      Math.max(width, height * this.tileAspect),
      Math.max(height, width / this.tileAspect),
    ]
    wanted.forEach((mm, axis) => {
      const middle = (view.mnMM[axis] + view.mxMM[axis]) / 2
      view.fovMM[axis] = mm
      view.mnMM[axis] = middle - mm / 2
      view.mxMM[axis] = middle + mm / 2
    })
    return view
  }

  override keyDownListener(): void {}
  override keyUpListener(): void {}
  override resetBriCon(): void {}
}

const HEAD_COLOR = [215, 220, 230, 255]
const BRAIN_COLOR = [225, 225, 225, 255]
const HEAD_OPACITY = 0.45
/** From the front left and a little above. */
const FIRST_AZIMUTH = 215
const FIRST_ELEVATION = 15
const MIN_SCALE = 0.7
const MAX_SCALE = 8

export interface ScenePosition {
  x: number
  y: number
}

/** One canvas that shows the head, or the brain in it, in 3D. */
export class HeadScene {
  private readonly nv: OurNiivue
  private latestShow = 0
  private brain: NVMesh[] = []

  constructor(onDrawn: () => void) {
    this.nv = new OurNiivue({
      dragAndDropEnabled: false,
      isOrientCube: false,
      show3Dcrosshair: false,
      backColor: [0, 0, 0, 1],
      logLevel: 'error',
      loadingText: '',
      crosshairWidth: 0,
    })
    this.nv.setMouseEventConfig({
      leftButton: { primary: DRAG_MODE.crosshair },
      rightButton: DRAG_MODE.none,
      centerButton: DRAG_MODE.none,
    })
    this.nv.onDrawn = onDrawn
    this.nv.onWheel = ({ deltaY }) => {
      const wanted = this.nv.scene.volScaleMultiplier * Math.exp(-deltaY * ZOOM_PER_WHEEL_PX)
      this.nv.setScale(Math.min(MAX_SCALE, Math.max(MIN_SCALE, wanted)))
    }
  }

  async attach(canvas: HTMLCanvasElement): Promise<void> {
    await this.nv.attachToCanvas(canvas)
    this.nv.setSliceType(SLICE_TYPE.RENDER)
    this.nv.setRenderAzimuthElevation(FIRST_AZIMUTH, FIRST_ELEVATION)
  }

  dispose(): void {
    this.latestShow++ // what is still loading is no longer wanted
    release(this.nv)
  }

  async showHead(file: string): Promise<void> {
    const request = ++this.latestShow
    const head = await this.load(file, HEAD_COLOR, HEAD_OPACITY)
    if (request !== this.latestShow) return
    this.brain = []
    this.replaceMeshes([head])
  }

  /** The two hemispheres, moved from the T1's own space to that of the CT. */
  async showBrain({ lh, rh }: Surfaces, toCt: Matrix, opacity: number): Promise<void> {
    const request = ++this.latestShow
    const sides = await Promise.all([lh, rh].map((file) => this.load(file, BRAIN_COLOR, opacity)))
    if (request !== this.latestShow) return
    this.brain = sides.map((side) => this.moved(side, toCt))
    this.replaceMeshes(this.brain)
  }

  /** Turned and sized as at the start. */
  fit(): void {
    this.nv.setScale(1)
    this.nv.setRenderAzimuthElevation(FIRST_AZIMUTH, FIRST_ELEVATION)
  }

  setBrainOpacity(opacity: number): void {
    for (const mesh of this.brain) mesh.opacity = opacity
    if (this.brain.length > 0) this.nv.drawScene()
  }

  private async load(file: string, color: number[], opacity: number): Promise<NVMesh> {
    const buffer = await readCaseFile(file)
    return NVMesh.loadFromUrl({ ...named(file), buffer, gl: this.nv.gl, rgba255: color, opacity })
  }

  /** NiiVue measures a mesh only when it is made, so one that moves is made again. */
  private moved(mesh: NVMesh, matrix: Matrix): NVMesh {
    const { gl } = this.nv
    const points = new Float32Array(mesh.pts.length)
    for (let at = 0; at < points.length; at += 3) {
      points.set(transform(matrix, mesh.pts.subarray(at, at + 3)), at)
    }
    const { tris, name, rgba255, opacity } = mesh
    mesh.unloadMesh(gl)
    return new NVMesh(points, tris!, name, rgba255, opacity, true, gl)
  }

  private replaceMeshes(meshes: NVMesh[]): void {
    for (const old of [...this.nv.meshes]) this.nv.removeMesh(old)
    for (const mesh of meshes) this.nv.addMesh(mesh)
    this.nv.drawScene()
  }

  /** The lowest and highest corner of the head, once it is shown. */
  extent(): [Point, Point] | null {
    if (this.nv.meshes.length === 0) return null
    const [low, high] = this.nv.sceneExtentsMinMax()
    return [
      [low[0], low[1], low[2]],
      [high[0], high[1], high[2]],
    ]
  }

  /** Where a point is drawn, in CSS pixels from the canvas's top left corner. */
  toCanvas(point: Point): ScenePosition {
    const { canvas, scene } = this.nv
    const whole = [0, 0, 0, 0]
    const { renderAzimuth, renderElevation } = scene
    const [m] = this.nv.calculateMvpMatrix(null, whole, renderAzimuth, renderElevation)
    const [x, y] = [0, 1].map(
      (row) => m[row] * point[0] + m[4 + row] * point[1] + m[8 + row] * point[2] + m[12 + row],
    )
    return {
      x: ((x + 1) / 2) * canvas!.clientWidth,
      y: ((1 - y) / 2) * canvas!.clientHeight,
    }
  }
}

/** NiiVue tells the format by the name, and wants a URL even for what is already read. */
function named(file: string): { url: string; name: string } {
  return { url: file, name: fileName(file) }
}

function waitingEvents(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve))
}

function release(nv: Niivue): void {
  const { gl } = nv
  nv.cleanup()
  gl.getExtension('WEBGL_lose_context')?.loseContext()
}

/** One canvas that shows slices of one scan, with a second scan laid over it. */
export class SliceScene {
  private readonly nv: OurNiivue
  private readonly images = new Map<string, Promise<NVImage>>()
  private tiles: Tile[] = [wholeTile('axial')]
  private wheel = { travelled: 0, at: 0 }
  private latestShow = 0
  /** Asked for before the first scan was loaded. */
  private firstCentre: Point | null = null

  constructor(onMoved: (position: Point) => void, onDrawn: () => void) {
    this.nv = new OurNiivue({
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
    })
    this.nv.setMouseEventConfig({
      leftButton: { primary: DRAG_MODE.crosshair, withShift: DRAG_MODE.pan },
      rightButton: DRAG_MODE.windowing,
      centerButton: DRAG_MODE.pan,
    })
    this.nv.onLocationChange = () => onMoved(this.position())
    this.nv.onDrawn = onDrawn
    this.nv.onWheel = (event) => this.scroll(event)
  }

  async attach(canvas: HTMLCanvasElement): Promise<void> {
    await this.nv.attachToCanvas(canvas)
    this.setTiles(this.tiles)
  }

  dispose(): void {
    release(this.nv)
  }

  /** NiiVue reslices every scan to the grid of the first one, so `base` keeps its own. */
  async show(base: Scan, overlay: Scan | null, overlayOpacity: number): Promise<void> {
    const request = ++this.latestShow
    const scans = overlay ? [base, overlay] : [base]
    const images = await Promise.all(scans.map((scan) => this.image(scan)))
    await waitingEvents() // of the many moves of a held key, only the last is drawn
    if (request !== this.latestShow) return

    const position = this.nv.volumes.length > 0 ? this.position() : this.firstCentre
    images.forEach((image, i) => {
      image.setAffine(multiply(scans[i].to_ct, image.originalAffine!))
      image.opacity = i === 0 ? 1 : overlayOpacity
    })
    this.nv.volumes = images
    this.nv.setVolume(images[0], 0)
    if (position) this.setCrosshair(position)
    this.nv.drawScene()
    this.nv.createOnLocationChange()
  }

  setTiles(tiles: Tile[]): void {
    this.tiles = tiles
    this.nv.setCustomLayout(
      tiles.map(({ plane, position }) => ({ sliceType: SLICE_TYPES[plane], position })),
    )
  }

  get planes(): Plane[] {
    return this.tiles.map(({ plane }) => plane)
  }

  /** Where the slice of a plane is drawn, in CSS pixels from the top left corner. */
  rectOf(plane: Plane): Rect | null {
    const tile = this.drawnTile(plane)
    if (!tile) return null
    const [left, top, width, height] = tile.leftTopWidthHeight.map(
      (px) => px / window.devicePixelRatio,
    )
    return { left, top, width, height }
  }

  planeAt(x: number, y: number): Plane | undefined {
    return this.planes.find((plane) => {
      const rect = this.rectOf(plane)
      return rect && contains(rect, x, y)
    })
  }

  private drawnTile(plane: Plane) {
    return this.nv.screenSlices.find(({ axCorSag }) => axCorSag === SLICE_TYPES[plane])
  }

  /** The point under the crosshair, in mm. */
  position(): Point {
    const mm = this.nv.frac2mm(this.nv.scene.crosshairPos)
    return [mm[0], mm[1], mm[2]]
  }

  /** Shows the slice through `point`; in a zoomed view, brings it to the middle. */
  centreOn(point: Point): void {
    if (this.nv.volumes.length === 0) {
      this.firstCentre = point
      return
    }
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

  /** The whole scan in the middle of each slice. */
  fit(): void {
    this.nv.setPan2Dxyzmm([0, 0, 0, MIN_ZOOM])
  }

  /** Where the slice of a plane comes nearest to a point, from the top left corner. */
  toCanvas(point: Point, plane: Plane): CanvasPosition | null {
    const tile = this.drawnTile(plane)
    if (!tile || this.nv.volumes.length === 0) return null
    const { right, up } = AXES[plane]
    const [left, top, width, height] = tile.leftTopWidthHeight
    const ratio = window.devicePixelRatio
    const nearest = this.nearestOnSlice(point, plane)
    const across = (nearest[right] - tile.leftTopMM[0]) / tile.fovMM[0]
    const upward = (nearest[up] - tile.leftTopMM[1]) / tile.fovMM[1]
    return {
      x: (left + across * width) / ratio,
      y: (top + (1 - upward) * height) / ratio,
      distanceMm: distance(point, nearest),
      pxPerMm: Math.abs(width / tile.fovMM[0]) / ratio,
    }
  }

  /** NiiVue cuts along the scan's voxel planes, which are tilted when the scan is. */
  private nearestOnSlice(point: Point, plane: Plane): Point {
    const { nv } = this
    const { through } = AXES[plane]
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
    const window = scan.kind === 'ct' ? CT_WINDOW_HU : {}
    const image = readCaseFile(scan.file).then((buffer) =>
      NVImage.loadFromUrl({ ...named(scan.file), buffer, ...window }),
    )
    this.images.set(scan.file, image)
    return image
  }

  private setCrosshair(point: Point): void {
    this.nv.scene.crosshairPos = this.nv.mm2frac(point)
  }

  private scroll(event: WheelEvent): void {
    const plane = this.planeAt(event.offsetX, event.offsetY)
    if (!plane) return
    if (event.ctrlKey || event.metaKey) this.zoomAt(event, plane)
    else this.scrollSlices(event, plane)
  }

  /** A turn of a mouse wheel moves at least one slice; a trackpad moves by distance. */
  private scrollSlices({ deltaY, timeStamp }: WheelEvent, plane: Plane): void {
    const isNewTurn = timeStamp - this.wheel.at > WHEEL_PAUSE_MS
    const start = isNewTurn ? Math.sign(deltaY) * WHEEL_PX_PER_SLICE : this.wheel.travelled
    const travelled = start + (isNewTurn ? 0 : deltaY)
    const slices = Math.trunc(travelled / WHEEL_PX_PER_SLICE)
    this.wheel = { travelled: travelled - slices * WHEEL_PX_PER_SLICE, at: timeStamp }
    const move: Point = [0, 0, 0]
    move[AXES[plane].through] = -slices
    if (slices !== 0) this.nv.moveCrosshairInVox(...move)
  }

  /** Keeps the point under the pointer in place. */
  private zoomAt({ deltaY, offsetX, offsetY }: WheelEvent, plane: Plane): void {
    const tile = this.drawnTile(plane)
    if (!tile) return
    const { right, up } = AXES[plane]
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
