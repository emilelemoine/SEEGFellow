import { useEffect, useState } from 'react'
import { version } from '../../package.json'
import { fileName } from './files'
import { openCase, pickAndOpenCase, setState } from './store'

export function Welcome() {
  const [recent, setRecent] = useState<string[]>([])
  const refresh = () => void window.seeg.recentCases().then(setRecent)
  useEffect(refresh, [])
  const [newerVersion, setNewerVersion] = useState<string | null>(null)
  useEffect(() => void window.seeg.newerVersion().then(setNewerVersion), [])

  return (
    <div className="welcome">
      <h1>SEEGFellow</h1>
      {newerVersion && (
        <p className="welcome-update" role="status">
          Version {newerVersion} is on the shared drive.
          <button className="button" onClick={() => void window.seeg.showUpdate()}>
            Show it
          </button>
        </p>
      )}
      <div className="welcome-actions">
        <button className="button primary" onClick={() => setState({ sheet: 'new-case' })}>
          New case
        </button>
        <button className="button" onClick={() => void pickAndOpenCase()}>
          Open case
        </button>
      </div>
      {recent.length > 0 && (
        <section>
          <h2>Recent cases</h2>
          <ul>
            {recent.map((folder) => (
              <li key={folder}>
                <button title={folder} onClick={() => void openCase(folder).then(refresh)}>
                  {fileName(folder)}
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
      <button
        className="welcome-diagnostics quiet"
        onClick={() => setState({ sheet: 'diagnostics' })}
      >
        Diagnostics
      </button>
      <p className="welcome-build quiet">Version {version} · {__BUILD__}</p>
    </div>
  )
}
