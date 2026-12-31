import { type ReactNode, useState } from 'react'
import type { EngineError, PatientFiles } from '../shared/protocol'
import { createCase, setState, useStore } from './store'

type Source = keyof PatientFiles

const SCAN_ROWS = [
  { field: 't1', label: 'T1' },
  { field: 'ct', label: 'CT' },
] as const
const SOURCE_NAMES: Record<Source, string> = { t1: 'T1', ct: 'CT', ros: 'robot plan' }
const SOURCES = Object.keys(SOURCE_NAMES) as Source[]
const NO_FILES: PatientFiles = { t1: null, ct: null, ros: null }

/** Windows allows none of these in the name of a folder. */
const NOT_IN_NAMES = /[\\/:*?"<>|]/g

export function NewCase() {
  const creating = useStore((s) => s.creating)
  const error = useStore((s) => s.createError)
  const [patientFolder, setPatientFolder] = useState<string | null>(null)
  const [folderNote, setFolderNote] = useState('')
  const [files, setFiles] = useState(NO_FILES)
  const [parent, setParent] = useState<string | null>(null)
  const [name, setName] = useState('')

  const { t1, ct, ros } = files
  const caseName = name.trim()
  const caseFolder = parent && caseName ? `${parent}/${caseName}` : null
  const close = () => setState({ sheet: null, createError: null })
  const setFile = (field: Source, path: string | null) => {
    if (path) setFiles((current) => ({ ...current, [field]: path }))
  }
  /** Replaces every file and the place to save in, so nothing of another patient is left. */
  const fillFrom = async (folder: string | null) => {
    if (!folder) return
    setPatientFolder(folder)
    setParent(folder)
    try {
      const found = await window.seeg.findPatientFiles(folder)
      setFiles(found)
      setFolderNote(noteOn(found))
    } catch {
      setFiles(NO_FILES)
      setFolderNote('This folder could not be read.')
    }
  }
  const create = () => {
    if (!t1 || !ct || !caseFolder) return
    void createCase({ folder: caseFolder, name: caseName, t1, ct, ros })
  }
  const errorOf = (field: Source) => (error?.field === field ? error : null)
  const isRowError = SOURCES.some((field) => errorOf(field))

  return (
    <div className="sheet-backdrop">
      <section
        className="sheet"
        role="dialog"
        aria-label="New case"
        onKeyDown={(event) => event.key === 'Escape' && close()}
      >
        <h2>New case</h2>
        <SheetRow label="Patient" field="patient">
          <button
            className="button"
            onClick={() => void window.seeg.pickFolder().then(fillFrom)}
          >
            Patient folder...
          </button>
          <ChosenPath path={patientFolder} placeholder="Fills in the rows below" />
        </SheetRow>
        {folderNote && (
          <p className="sheet-note quiet" role="status">
            {folderNote}
          </p>
        )}
        {SCAN_ROWS.map(({ field, label }) => (
          <SheetRow key={field} label={label} field={field} error={errorOf(field)}>
            <button
              className="button"
              onClick={() => void window.seeg.pickFile().then((path) => setFile(field, path))}
            >
              File...
            </button>
            <button
              className="button"
              onClick={() => void window.seeg.pickFolder().then((path) => setFile(field, path))}
            >
              DICOM folder...
            </button>
            <ChosenPath path={files[field]} />
          </SheetRow>
        ))}
        <SheetRow label="Robot plan" field="ros" error={errorOf('ros')}>
          <button
            className="button"
            onClick={() => void window.seeg.pickPlan().then((path) => setFile('ros', path))}
          >
            .ros file...
          </button>
          <ChosenPath path={ros} placeholder="Optional, names the electrodes" />
          {ros && (
            <button
              aria-label="Leave out the robot plan"
              onClick={() => setFiles((current) => ({ ...current, ros: null }))}
            >
              ×
            </button>
          )}
        </SheetRow>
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
            <ChosenPath path={caseFolder ?? parent} />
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
            disabled={!t1 || !ct || !caseFolder || creating}
            onClick={create}
          >
            {creating ? 'Creating...' : 'Create'}
          </button>
        </div>
      </section>
    </div>
  )
}

function noteOn(found: PatientFiles): string {
  const absent = SOURCES.filter((field) => !found[field]).map((field) => SOURCE_NAMES[field])
  return absent.length > 0 ? `Not found, or more than one: ${absent.join(', ')}` : ''
}

interface SheetRowProps {
  label: string
  field: string
  error?: EngineError | null
  children: ReactNode
}

function SheetRow({ label, field, error, children }: SheetRowProps) {
  return (
    <div className="sheet-row" data-field={field}>
      <span className="sheet-label">{label}</span>
      <div className="sheet-inputs">{children}</div>
      {error && <RowError error={error} />}
    </div>
  )
}

interface ChosenPathProps {
  path: string | null
  placeholder?: string
}

function ChosenPath({ path, placeholder = 'Nothing chosen' }: ChosenPathProps) {
  return (
    <span className="chosen-path" title={path ?? undefined}>
      <bdi>{path ?? placeholder}</bdi>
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
