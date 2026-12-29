import { acceptAlignment, alignAutomatically, movingScan, useStore } from './store'

export function AlignPanel() {
  const scan = useStore(movingScan)
  const isRunning = useStore((s) => s.jobs.some((job) => job.name === 'align'))
  if (!scan) return null
  return (
    <div className="align-panel">
      <p>Aligning {scan.name} to the {scan.kind === 't1' ? 'CT' : 'T1'}</p>
      <p className="quiet">Arrows move it, Q and W turn it, with Shift for less. X hides it.</p>
      <div className="align-actions">
        <button
          className="button"
          disabled={isRunning}
          onClick={() => void alignAutomatically(scan.id)}
        >
          {scan.alignment === 'identity' ? 'Run automatic' : 'Run automatic again'}
        </button>
        <button className="button" onClick={() => void acceptAlignment()}>Accept</button>
      </div>
    </div>
  )
}
