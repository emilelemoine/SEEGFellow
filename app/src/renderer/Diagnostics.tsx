import { Fragment, useEffect, useState } from 'react'
import { appFindings, asText, engineFindings, type Finding } from './diagnosis'
import { setState } from './store'

const NO_ANSWER: Finding[] = [{ label: 'Engine', value: 'no answer yet' }]

export function Diagnostics() {
  const [app, setApp] = useState<Finding[]>([])
  const [engine, setEngine] = useState(NO_ANSWER)
  const [isCopied, setIsCopied] = useState(false)
  useEffect(() => {
    void appFindings().then(setApp)
    void engineFindings().then(setEngine)
  }, [])

  const findings = [...app, ...engine]
  const copy = async () => {
    await navigator.clipboard.writeText(asText(findings))
    setIsCopied(true)
  }

  return (
    <div className="sheet-backdrop">
      <section className="sheet diagnostics" role="dialog" aria-label="Diagnostics">
        <h2>Diagnostics</h2>
        <dl>
          {findings.map(({ label, value }) => (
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
          <button className="button primary" onClick={() => void copy()}>
            {isCopied ? 'Copied' : 'Copy'}
          </button>
        </div>
      </section>
    </div>
  )
}
