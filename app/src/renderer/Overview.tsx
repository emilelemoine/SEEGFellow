import { type MouseEvent, useEffect, useMemo, useRef, useState } from 'react'
import type { Rect } from './alongLayout'
import { HeadScene } from './nv'
import { contactAt, drawOverview } from './overviewMarks'
import {
  getState,
  makeHeadSurface,
  selectContactOf,
  setState,
  t1IsUnaligned,
  useStore,
} from './store'

const CLICK_SLACK_PX = 3

/** Null until there are surfaces, their files are written and the T1 is in place. */
function useBrain() {
  const surfaces = useStore((s) => s.case?.surfaces)
  const t1 = useStore((s) => s.case?.scans.find((scan) => scan.kind === 't1'))
  const isUnaligned = useStore(t1IsUnaligned)
  const isRemade = useStore((s) => s.jobs.some((job) => job.name === 'surfaces'))
  const isReady = !isUnaligned && !isRemade
  return useMemo(
    () => (surfaces && t1 && isReady ? { surfaces, toCt: t1.to_ct } : null),
    [surfaces, t1, isReady],
  )
}

/** Every electrode in the brain or the head. Stays loaded, so it keeps how it is turned. */
export function Overview({ rect, isVisible }: { rect: Rect; isVisible: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const marks = useRef<HTMLCanvasElement>(null)
  const pressed = useRef({ x: 0, y: 0 })
  const [scene, setScene] = useState<HeadScene | null>(null)
  const shown = useRef<ReturnType<typeof useBrain> | undefined>(undefined)
  const brain = useBrain()
  const lacksOnlyAlignment = useStore((s) => Boolean(s.case?.surfaces) && t1IsUnaligned(s))
  const isWhole = useStore((s) => s.view === '3d')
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

  useEffect(() => {
    if (!scene || !isVisible || shown.current === brain) return
    shown.current = brain
    const load = async () => {
      if (brain) {
        await scene.showBrain(brain.surfaces, brain.toCt, getState().brainOpacity)
        setNote('')
        return
      }
      const file = await makeHeadSurface()
      if (shown.current !== brain) return // the brain was ready first
      if (file) await scene.showHead(file)
      setNote(file ? '' : 'The head could not be drawn.')
    }
    void load().catch(() => {
      setNote('')
      setState({ error: { message: 'The 3D view could not be drawn.', retry: null } })
    })
  }, [scene, isVisible, brain])

  const brainOpacity = useStore((s) => s.brainOpacity)
  useEffect(() => scene?.setBrainOpacity(brainOpacity), [scene, brainOpacity])

  const fits = useStore((s) => s.fits)
  useEffect(() => {
    if (fits > 0) scene?.fit()
  }, [scene, fits])

  const changes = [
    useStore((s) => s.case?.electrodes),
    useStore((s) => s.hidden),
    useStore((s) => s.electrodeId),
    useStore((s) => s.contactNumber),
    useStore((s) => s.labels),
    useStore((s) => s.pointScale),
    useStore((s) => s.textSize),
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

  const hint = lacksOnlyAlignment
    ? 'Brain surface appears when the T1 is aligned.'
    : 'Brain surface appears when brain regions are ready.'
  const canGetBrain = useStore((s) => s.exported === null)
  const text = note || (isWhole && !brain && canGetBrain ? hint : '')
  return (
    <div className={isVisible ? 'overview' : 'overview off'} style={rect}>
      <canvas
        ref={canvas}
        onMouseDown={({ clientX, clientY }) => (pressed.current = { x: clientX, y: clientY })}
        onClick={onClick}
      />
      <canvas ref={marks} className="marks" />
      {text && <p className="view-note quiet">{text}</p>}
    </div>
  )
}
