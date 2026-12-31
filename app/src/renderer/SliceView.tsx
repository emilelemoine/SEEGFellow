import { type MouseEvent, useEffect, useMemo, useRef, useState } from 'react'
import { AlignPanel } from './AlignPanel'
import { SliceScene } from './nv'
import type { Rect } from './alongLayout'
import { drawMarks } from './marks'
import { PlacePanel } from './PlacePanel'
import {
  clickSlice,
  getState,
  isPlane,
  setState,
  startAligning,
  t1IsUnaligned,
  useStore,
} from './store'
import { FOUR_TILES, wholeTile } from './tiles'

/** A press that moved further than this was a drag. */
const CLICK_SLACK_PX = 3

export function SliceView({ rect, isVisible }: { rect: Rect; isVisible: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const marks = useRef<HTMLCanvasElement>(null)
  const [scene, setScene] = useState<SliceScene | null>(null)
  const [loading, setLoading] = useState(true)
  const view = useStore((s) => s.view)
  const slicePlane = useStore((s) => s.slicePlane)
  const plane = isPlane(view) ? view : slicePlane
  const tiles = useMemo(
    () => (view === 'four' ? FOUR_TILES : [wholeTile(plane)]),
    [view, plane],
  )
  const base = useStore((s) => s.case?.scans.find((scan) => scan.id === s.shownScan))
  const over = useStore((s) => s.case?.scans.find((scan) => scan.id === s.overlayScan))
  const move = useStore((s) => s.unsentMove)
  const overlay = useMemo(
    () => (over && move?.scanId === over.id ? { ...over, to_ct: move.matrix } : over),
    [over, move],
  )
  const isAligning = useStore((s) => s.mode === 'align')
  const isMisplaced = useStore(
    (s) => t1IsUnaligned(s) && (s.shownScan !== 'ct' || s.overlayScan !== null),
  )
  const opacity = useStore((s) => s.overlayOpacity)
  const centre = useStore((s) => s.centre)
  const pressed = useRef({ x: 0, y: 0 })

  useEffect(() => {
    const created: SliceScene = new SliceScene(
      (crosshair) => setState({ crosshair }),
      () => drawMarks(marks.current!, created, getState()),
    )
    void created.attach(canvas.current!).then(() => setScene(created))
    return () => created.dispose()
  }, [])

  useEffect(() => {
    scene?.setTiles(tiles)
  }, [scene, tiles])

  useEffect(() => setLoading(true), [scene, base?.file, over?.file])

  useEffect(() => {
    if (!scene || !base) return
    scene
      .show(base, overlay ?? null, opacity)
      .catch(() =>
        setState({ error: { message: `The ${base.name} could not be shown.`, retry: null } }),
      )
      .finally(() => setLoading(false))
  }, [scene, base, overlay, opacity])

  useEffect(() => {
    if (centre) scene?.centreOn(centre)
  }, [scene, centre])

  const fits = useStore((s) => s.fits)
  useEffect(() => {
    if (fits > 0) scene?.fit()
  }, [scene, fits])

  // The scene redraws the marks when it moves; this does it when the marks change.
  const changes = [
    useStore((s) => s.case?.electrodes),
    useStore((s) => s.hidden),
    useStore((s) => s.electrodeId),
    useStore((s) => s.contactNumber),
    useStore((s) => s.placing),
    useStore((s) => s.labels),
    useStore((s) => s.showMarks),
    rect.width,
    rect.height,
  ]
  useEffect(() => {
    if (scene) drawMarks(marks.current!, scene, getState())
  }, [scene, ...changes])

  const onClick = ({ clientX, clientY }: MouseEvent) => {
    const { x, y } = pressed.current
    const isDrag = Math.hypot(clientX - x, clientY - y) > CLICK_SLACK_PX
    if (!scene || isDrag) return
    // A click beside the scan does not move the crosshair, so it is no place in the scan.
    const box = canvas.current!.getBoundingClientRect()
    const clicked = scene.planeAt(clientX - box.left, clientY - box.top)
    const crosshair = clicked && scene.toCanvas(scene.position(), clicked)
    const away = crosshair
      ? Math.hypot(crosshair.x + box.left - clientX, crosshair.y + box.top - clientY)
      : Infinity
    if (away <= CLICK_SLACK_PX) clickSlice(scene.position())
  }

  return (
    <div className={isVisible ? 'slice-view' : 'slice-view off'} style={rect}>
      <canvas
        ref={canvas}
        onMouseDown={({ clientX, clientY }) => (pressed.current = { x: clientX, y: clientY })}
        onClick={onClick}
      />
      <canvas ref={marks} className="marks" />
      {isAligning && <AlignPanel />}
      <PlacePanel />
      {isMisplaced && !isAligning && (
        <div className="view-warning">
          <p>The T1 is not aligned to the CT. Contacts are not in their true place on this scan.</p>
          <button className="button" onClick={() => startAligning('t1')}>
            Align T1
          </button>
        </div>
      )}
      {loading && <p className="view-note quiet">Loading {base?.name}...</p>}
    </div>
  )
}
