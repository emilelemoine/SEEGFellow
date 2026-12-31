import { useEffect, useState } from 'react'
import { fileName } from './files'
import { openCase, pickAndOpenCase, setState } from './store'

export function Welcome() {
  const [recent, setRecent] = useState<string[]>([])
  const refresh = () => void window.seeg.recentCases().then(setRecent)
  useEffect(refresh, [])

  return (
    <div className="welcome">
      <h1>SEEGFellow</h1>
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
      <p className="welcome-build quiet">Build {__BUILD__}</p>
    </div>
  )
}
