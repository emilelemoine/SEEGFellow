import { Fragment, useEffect, useState } from 'react'
import { asText, diagnose, type Finding } from './diagnosis'
import { setState } from './store'

export function Diagnostics() {
  const [findings, setFindings] = useState<Finding[] | null>(null)
  const [isCopied, setIsCopied] = useState(false)
  useEffect(() => void diagnose().then(setFindings), [])

  const copy = async (found: Finding[]) => {
    await navigator.clipboard.writeText(asText(found))
    setIsCopied(true)
  }

  return (
    <div className="sheet-backdrop">
      <section className="sheet diagnostics" role="dialog" aria-label="Diagnostics">
        <h2>Diagnostics</h2>
        {!findings && <p className="quiet">Checking this computer...</p>}
        <dl>
          {findings?.map(({ label, value }) => (
            <Fragment key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </Fragment>
          ))}
        </dl>
        <div className="sheet-actions">
          <button className="button" onClick={() => setState({ sheet: null })}>
            Close
          </button>
          <button
            className="button primary"
            disabled={!findings}
            onClick={() => findings && void copy(findings)}
          >
            {isCopied ? 'Copied' : 'Copy'}
          </button>
        </div>
      </section>
    </div>
  )
}
