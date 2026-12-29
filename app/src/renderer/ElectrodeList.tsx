import { type FocusEvent, type KeyboardEvent, useEffect, useRef } from 'react'
import type { Electrode } from '../shared/protocol'
import { electrodeColor, flagText } from './electrodes'
import {
  selectElectrode,
  setState,
  startAdding,
  toggleHidden,
  updateElectrode,
  useStore,
} from './store'

export function ElectrodeList() {
  const electrodes = useStore((s) => s.case?.electrodes) ?? []
  const isFinding = useStore((s) => s.jobs.some((job) => job.name === 'propose'))
  const isEmpty = electrodes.length === 0
  return (
    <>
      <ul className="electrode-list">
        {electrodes.map((electrode) => (
          <Row key={electrode.id} electrode={electrode} />
        ))}
      </ul>
      {isFinding && <p className="list-note quiet">Finding electrodes...</p>}
      {isEmpty && !isFinding && (
        <p className="list-note quiet">
          No electrodes found. Press N and click the deepest contact, then the entry point.
        </p>
      )}
      <button className="add-electrode" title="N" onClick={startAdding}>
        + Add electrode
      </button>
    </>
  )
}

function Row({ electrode }: { electrode: Electrode }) {
  const { id, name, contacts, flags, reviewed } = electrode
  const isSelected = useStore((s) => s.electrodeId === id)
  const isHidden = useStore((s) => s.hidden.has(id))
  const isRenaming = useStore((s) => s.renaming === id)
  const row = useRef<HTMLLIElement>(null)
  useEffect(() => {
    if (isSelected) row.current?.scrollIntoView({ block: 'nearest' })
  }, [isSelected])

  return (
    <li ref={row} className={isSelected ? 'row selected' : 'row'} data-electrode={id} onClick={() => selectElectrode(id)}>
      <span className="dot" style={{ background: `var(${electrodeColor(electrode)})` }} />
      {isRenaming ? (
        <NameField electrode={electrode} />
      ) : (
        <button
          className={name ? 'row-name' : 'row-name quiet'}
          onDoubleClick={() => setState({ renaming: id })}
        >
          {name || 'unnamed'}
        </button>
      )}
      <span className="row-count">{contacts.length}</span>
      <span
        className="warning"
        title={flags.map((flag) => flagText(flag, electrode)).join('\n') || undefined}
      >
        {flags.length > 0 && '⚠\uFE0E'}
      </span>
      <button
        className={reviewed ? 'tick on' : 'tick'}
        aria-label="Reviewed"
        aria-pressed={reviewed}
        title={reviewed ? 'Reviewed' : 'Mark as reviewed'}
        onClick={(event) => {
          event.stopPropagation()
          void updateElectrode(id, { reviewed: !reviewed })
        }}
      >
        ✓
      </button>
      <button
        className={isHidden ? 'eye off' : 'eye'}
        aria-label={isHidden ? 'Show' : 'Hide'}
        aria-pressed={!isHidden}
        title={isHidden ? 'Show in the views' : 'Hide in the views'}
        onClick={(event) => {
          event.stopPropagation()
          toggleHidden(id)
        }}
      >
        <svg viewBox="0 0 16 16" width="14" height="14">
          <path d="M1 8q7-9 14 0q-7 9-14 0z" />
          <circle cx="8" cy="8" r="2" />
        </svg>
      </button>
    </li>
  )
}

/** Enter or leaving the field keeps the name, Esc does not. */
function NameField({ electrode }: { electrode: Electrode }) {
  const isReverted = useRef(false)
  const finish = (event: FocusEvent<HTMLInputElement>) => {
    const name = event.target.value.trim()
    setState({ renaming: null })
    if (!isReverted.current && name !== electrode.name) void updateElectrode(electrode.id, { name })
  }
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== 'Enter' && event.key !== 'Escape') return
    isReverted.current = event.key === 'Escape'
    event.currentTarget.blur()
  }
  return (
    <input
      className="name-field"
      aria-label="Electrode name"
      autoFocus
      defaultValue={electrode.name}
      onFocus={(event) => event.target.select()}
      onKeyDown={onKeyDown}
      onBlur={finish}
    />
  )
}
