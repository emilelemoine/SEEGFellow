import { useEffect, useRef, useState } from 'react'
import { type Plane, SliceScene } from './nv'
import { drawMarks } from './marks'
import { setState, useStore } from './store'

export function SliceView() {
  const canvas = useRef<HTMLCanvasElement>(null)
  const marks = useRef<HTMLCanvasElement>(null)
  const [scene, setScene] = useState<SliceScene | null>(null)
  const [loading, setLoading] = useState(true)
  const view = useStore((s) => s.view)
  const base = useStore((s) => s.case?.scans.find((scan) => scan.id === s.shownScan))
  const overlay = useStore((s) => s.case?.scans.find((scan) => scan.id === s.overlayScan))
  const opacity = useStore((s) => s.overlayOpacity)
  const centre = useStore((s) => s.centre)

  useEffect(() => {
    const created: SliceScene = new SliceScene(
      (crosshair) => setState({ crosshair }),
      () => drawMarks(marks.current!, created),
    )
    void created.attach(canvas.current!).then(() => setScene(created))
    return () => created.dispose()
  }, [])

  useEffect(() => scene?.setPlane(view as Plane), [scene, view])

  useEffect(() => {
    if (!scene || !base) return
    setLoading(true)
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

  return (
    <div className="slice-view">
      <canvas ref={canvas} />
      <canvas ref={marks} className="marks" />
      {loading && <p className="view-note quiet">Loading {base?.name}...</p>}
    </div>
  )
}
