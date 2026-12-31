import { fileName } from './files'
import { cancelJob, placeAtCrosshair, useStore } from './store'

export function StatusBar() {
  return (
    <footer className="status-bar">
      <Position />
      <AddHint />
      <Saved />
      <JobStatus />
    </footer>
  )
}

/** Where the crosshair is. */
export function Position() {
  const crosshair = useStore((s) => s.crosshair)
  const place = useStore(placeAtCrosshair)
  if (!crosshair) return null
  const [right, anterior, superior] = crosshair.map((mm) => mm.toFixed(1))
  return (
    <span className="position">
      <span>R {right}</span>
      <span>A {anterior}</span>
      <span>S {superior}</span>
      <span>{place}</span>
    </span>
  )
}

function AddHint() {
  const isAdding = useStore((s) => s.mode === 'add-electrode')
  const hasTarget = useStore((s) => s.newTarget !== null)
  if (!isAdding) return null
  return (
    <span className="add-hint">
      {hasTarget ? 'Click where the electrode enters the skull' : 'Click the deepest contact'}
    </span>
  )
}

function Saved() {
  const path = useStore((s) => s.savedTo)
  if (!path) return null
  return <span title={path}>Saved {fileName(path)}</span>
}

function JobStatus() {
  const jobs = useStore((s) => s.jobs)
  const running = jobs.find((job) => job.running)
  const waiting = jobs.filter((job) => !job.running).length
  return (
    <div className="job-status">
      {waiting > 0 && <span className="quiet">{waiting} waiting</span>}
      {running && (
        <>
          <span>{running.message}</span>
          <progress value={running.fraction} />
          <span>{Math.round(running.fraction * 100)}%</span>
          <button onClick={() => cancelJob(running.id)}>Cancel</button>
        </>
      )}
    </div>
  )
}
