import { useState } from 'react'
import type { EngineError } from '../shared/protocol'
import { createCase, setState, useStore } from './store'

const SCAN_ROWS = [
  { field: 't1', label: 'T1' },
  { field: 'ct', label: 'CT' },
] as const

/** Windows allows none of these in the name of a folder. */
const NOT_IN_NAMES = /[\\/:*?"<>|]/g

export function NewCase() {
  const creating = useStore((s) => s.creating)
  const error = useStore((s) => s.createError)
  const [scans, setScans] = useState<{ t1: string | null; ct: string | null }>({
    t1: null,
    ct: null,
  })
  const [parent, setParent] = useState<string | null>(null)
  const [name, setName] = useState('')

  const { t1, ct } = scans
  const caseName = name.trim()
  const close = () => setState({ sheet: null, createError: null })
  const setScan = (field: 't1' | 'ct', path: string | null) => {
    if (path) setScans((current) => ({ ...current, [field]: path }))
  }
  const create = () => {
    if (!t1 || !ct || !parent) return
    void createCase({ folder: `${parent}/${caseName}`, name: caseName, t1, ct })
  }
  const isRowError = SCAN_ROWS.some(({ field }) => field === error?.field)

  return (
    <div className="sheet-backdrop">
      <section
        className="sheet"
        role="dialog"
        aria-label="New case"
        onKeyDown={(event) => event.key === 'Escape' && close()}
      >
        <h2>New case</h2>
        {SCAN_ROWS.map(({ field, label }) => (
          <div className="sheet-row" key={field} data-field={field}>
            <span className="sheet-label">{label}</span>
            <div className="sheet-inputs">
              <button
                className="button"
                onClick={() => void window.seeg.pickFile().then((path) => setScan(field, path))}
              >
                File...
              </button>
              <button
                className="button"
                onClick={() => void window.seeg.pickFolder().then((path) => setScan(field, path))}
              >
                DICOM folder...
              </button>
              <ChosenPath path={scans[field]} />
            </div>
            {error?.field === field && <RowError error={error} />}
          </div>
        ))}
        <div className="sheet-row">
          <span className="sheet-label">Save in</span>
          <div className="sheet-inputs">
            <button
              className="button"
              onClick={() =>
                void window.seeg.pickFolder().then((path) => path && setParent(path))
              }
            >
              Folder...
            </button>
            <ChosenPath path={parent} />
          </div>
          <input
            className="text-field"
            placeholder="Case name"
            aria-label="Case name"
            value={name}
            onChange={(event) => setName(event.target.value.replace(NOT_IN_NAMES, ''))}
          />
        </div>
        {error && !isRowError && <RowError error={error} />}
        <div className="sheet-actions">
          <button className="button" onClick={close}>
            Close
          </button>
          <button
            className="button primary"
            disabled={!t1 || !ct || !parent || !caseName || creating}
            onClick={create}
          >
            {creating ? 'Creating...' : 'Create'}
          </button>
        </div>
      </section>
    </div>
  )
}

function ChosenPath({ path }: { path: string | null }) {
  return (
    <span className="chosen-path" title={path ?? undefined}>
      <bdi>{path ?? 'Nothing chosen'}</bdi>
    </span>
  )
}

function RowError({ error }: { error: EngineError }) {
  return (
    <p className="row-error" role="alert">
      {error.message}
    </p>
  )
}
