import {
  type CSSProperties,
  type DragEvent,
  type FocusEvent,
  Fragment,
  type KeyboardEvent,
  type MouseEvent,
  useEffect,
  useRef,
  useState,
} from 'react'
import { flushSync } from 'react-dom'
import type { Electrode, Side } from '../shared/protocol'
import { electrodeColor, flagText, missingFromCt, placeAmongOthers, planIsMisfit, SIDES } from './electrodes'
import { ElectrodeMeasurement } from './ElectrodeMeasurement'
import { EyeButton } from './EyeButton'
import { showContextMenu } from './Menu'
import { SideHeading } from './SideHeading'
import {
  moveElectrode,
  pickAndImportPlan,
  selectElectrode,
  setState,
  startAdding,
  updateElectrode,
  useStore,
} from './store'

const SELECTED_ANCHOR = '--selected-electrode'

/** Where a dragged electrode would go: in front of row `at` of a side, or after its last. */
interface Drop {
  side: Side
  at: number
}

export function ElectrodeList() {
  const opened = useStore((s) => s.case)
  const electrodes = opened?.electrodes ?? []
  const isFinding = useStore((s) => s.jobs.some((job) => job.name === 'propose'))
  const isEmpty = electrodes.length === 0
  const isMisfit = opened !== null && planIsMisfit(opened)
  const missing = opened && !isEmpty && !isMisfit ? missingFromCt(opened) : []
  const [dragged, setDragged] = useState<string | null>(null)
  const [drop, setDrop] = useState<Drop | null>(null)
  const menu = useRef<HTMLDivElement>(null)

  const stopDragging = () => {
    setDragged(null)
    setDrop(null)
  }
  const dragOver = (event: DragEvent, side: Side, at: number) => {
    if (!dragged) return
    event.preventDefault()
    event.stopPropagation()
    if (drop?.side === side && drop.at === at) return
    // React would apply this only later, and the drop may come before that.
    flushSync(() => setDrop({ side, at }))
  }
  const dragOverRow = (event: DragEvent, side: Side, row: number) => {
    const { top, height } = event.currentTarget.getBoundingClientRect()
    const isLowerHalf = event.clientY > top + height / 2
    dragOver(event, side, isLowerHalf ? row + 1 : row)
  }
  const letGo = () => {
    if (dragged && drop) {
      const peers = electrodes.filter((electrode) => electrode.side === drop.side)
      void moveElectrode(dragged, drop.side, placeAmongOthers(peers, dragged, drop.at))
    }
    stopDragging()
  }
  const openMenu = (event: MouseEvent, id: string) => {
    selectElectrode(id)
    showContextMenu(event, menu.current)
  }

  return (
    <>
      {!isEmpty && (
        <div className="electrode-list" onDrop={letGo}>
          {SIDES.map(({ side, title }) => {
            const peers = electrodes.filter((electrode) => electrode.side === side)
            const isDropAt = (at: number) => drop?.side === side && drop.at === at
            return (
              <section
                key={side}
                aria-label={title}
                onDragOver={(event) => dragOver(event, side, peers.length)}
              >
                <SideHeading
                  side={side}
                  title={title}
                  onDragOver={(event) => dragOver(event, side, 0)}
                />
                <ul>
                  {peers.map((electrode, row) => (
                    <Fragment key={electrode.id}>
                      {isDropAt(row) && <li className="drop-line" />}
                      <Row
                        electrode={electrode}
                        isDragged={dragged === electrode.id}
                        onDragStart={() => setDragged(electrode.id)}
                        onDragOver={(event) => dragOverRow(event, side, row)}
                        onDragEnd={stopDragging}
                        onContextMenu={(event) => openMenu(event, electrode.id)}
                      />
                    </Fragment>
                  ))}
                  {isDropAt(peers.length) && <li className="drop-line" />}
                </ul>
              </section>
            )
          })}
        </div>
      )}
      <div
        ref={menu}
        popover="auto"
        className="menu menu-electrode"
        style={{ positionAnchor: SELECTED_ANCHOR } as CSSProperties}
      >
        <ElectrodeMeasurement />
      </div>
      {isFinding && <p className="list-note quiet">Finding electrodes...</p>}
      {isEmpty && !isFinding && (
        <p className="list-note quiet">
          No electrodes found. Press N and click the deepest contact, then the outermost.
        </p>
      )}
      {isMisfit && (
        <p className="list-note warning">
          The robot plan does not fit these electrodes, so it named none of them. Check that it is
          the plan of this patient.
        </p>
      )}
      {missing.length > 0 && (
        <div className="list-note quiet">
          <p>Planned, not found in the CT. Click one to add it:</p>
          <div className="missing">
            {missing.map((name) => (
              <button key={name} className="button" onClick={() => startAdding(name)}>
                {name}
              </button>
            ))}
          </div>
        </div>
      )}
      <button className="add-electrode" title="N" onClick={() => startAdding()}>
        + Add electrode
      </button>
      {!isEmpty && (
        <button className="add-electrode" onClick={() => void pickAndImportPlan()}>
          Names from robot plan...
        </button>
      )}
    </>
  )
}

interface RowProps {
  electrode: Electrode
  isDragged: boolean
  onDragStart(): void
  onDragOver(event: DragEvent): void
  onDragEnd(): void
  onContextMenu(event: MouseEvent): void
}

function Row({ electrode, isDragged, onDragStart, ...handlers }: RowProps) {
  const { id, name, planned_name: plannedName, contacts, flags, reviewed } = electrode
  const isSelected = useStore((s) => s.electrodeId === id)
  const isRenaming = useStore((s) => s.renaming === id)
  const row = useRef<HTMLLIElement>(null)
  useEffect(() => {
    if (isSelected) row.current?.scrollIntoView({ block: 'nearest' })
  }, [isSelected])

  const classes = ['row', isSelected && 'selected', isDragged && 'dragged'].filter(Boolean)
  return (
    <li
      ref={row}
      className={classes.join(' ')}
      style={isSelected ? ({ anchorName: SELECTED_ANCHOR } as CSSProperties) : undefined}
      data-electrode={id}
      draggable={!isRenaming}
      onClick={() => selectElectrode(id)}
      onDragStart={(event) => {
        event.dataTransfer.effectAllowed = 'move'
        onDragStart()
      }}
      {...handlers}
    >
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
      {plannedName && plannedName !== name && (
        <span className="quiet" title="The robot plan has another name for this electrode">
          plan: {plannedName}
        </span>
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
      <EyeButton electrodeIds={[id]} />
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
