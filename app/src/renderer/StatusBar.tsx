import { cancelJob, useStore } from './store'

export function StatusBar() {
  return (
    <footer className="status-bar">
      <JobStatus />
    </footer>
  )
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
