import { type MouseEvent, useEffect, useRef, useState } from 'react'
import type { Rect } from './alongLayout'
import { HeadScene } from './nv'
import { contactAt, drawOverview } from './overviewMarks'
import { ctPlace, getState, makeHeadSurface, selectContactOf, setState, useStore } from './store'

const CLICK_SLACK_PX = 3

/** The head from the CT with every electrode in it. Stays loaded, so it keeps how it is turned. */
export function Overview({ rect, isVisible }: { rect: Rect; isVisible: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const marks = useRef<HTMLCanvasElement>(null)
  const pressed = useRef({ x: 0, y: 0 })
  const [scene, setScene] = useState<HeadScene | null>(null)
  const place = useStore(ctPlace)
  const drawnPlace = useRef<string | null>(null)
  const [isWanted, setIsWanted] = useState(false)
  const [note, setNote] = useState('Drawing the head...')

  useEffect(() => {
    if (isVisible) setIsWanted(true)
  }, [isVisible])

  useEffect(() => {
    if (!isWanted) return
    const created: HeadScene = new HeadScene(() => drawOverview(marks.current!, created, getState()))
    void created.attach(canvas.current!).then(() => setScene(created))
    return () => created.dispose()
  }, [isWanted])

  // The head is made from the CT, so it is made again wherever the CT is moved to.
  useEffect(() => {
    if (!scene || !isVisible || drawnPlace.current === place) return
    drawnPlace.current = place
    const load = async () => {
      const file = await makeHeadSurface()
      if (file) await scene.showHead(file)
      setNote(file ? '' : 'The head could not be drawn.')
    }
    void load().catch(() =>
      setState({ error: { message: 'The head could not be shown.', retry: null } }),
    )
  }, [scene, isVisible, place])

  const changes = [
    useStore((s) => s.case?.electrodes),
    useStore((s) => s.hidden),
    useStore((s) => s.electrodeId),
    useStore((s) => s.contactNumber),
    rect.width,
    rect.height,
  ]
  useEffect(() => {
    if (scene) drawOverview(marks.current!, scene, getState())
  }, [scene, ...changes])

  const onClick = ({ clientX, clientY }: MouseEvent) => {
    const { x, y } = pressed.current
    if (!scene || Math.hypot(clientX - x, clientY - y) > CLICK_SLACK_PX) return
    const box = canvas.current!.getBoundingClientRect()
    const hit = contactAt(scene, getState(), clientX - box.left, clientY - box.top)
    if (hit) selectContactOf(hit.electrode.id, hit.contact)
  }

  return (
    <div className={isVisible ? 'overview' : 'overview off'} style={rect}>
      <canvas
        ref={canvas}
        onMouseDown={({ clientX, clientY }) => (pressed.current = { x: clientX, y: clientY })}
        onClick={onClick}
      />
      <canvas ref={marks} className="marks" />
      {note && <p className="view-note quiet">{note}</p>}
    </div>
  )
}
