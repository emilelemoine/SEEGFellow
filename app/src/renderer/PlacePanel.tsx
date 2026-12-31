import { keepFocus } from './Menu'
import { chooseEnd, type End, finishPlacing, realignedElectrode, stopPlacing, useStore } from './store'

const ENDS: { end: End; title: string }[] = [
  { end: 'target', title: 'Deepest' },
  { end: 'entry', title: 'Outermost' },
]

/** For clicking the two ends of an electrode, a new one or one that is realigned. */
export function PlacePanel() {
  const placing = useStore((s) => s.placing)
  const realigned = useStore(realignedElectrode)
  if (!placing) return null
  const { id, name, active } = placing
  const title = id
    ? `Realigning ${realigned?.name || 'unnamed electrode'}`
    : `Adding ${name || 'an electrode'}`
  return (
    <section className="align-panel" aria-label={title} onMouseDown={keepFocus}>
      <p>{title}</p>
      <p className="quiet">
        Click the {active === 'target' ? 'deepest' : 'outermost'} contact.
        {id && ' P goes to the other end, Enter measures again.'}
      </p>
      <div className="align-actions">
        {ENDS.map(({ end, title }) => (
          <button
            key={end}
            className="toggle"
            aria-pressed={end === active}
            onClick={() => chooseEnd(end)}
          >
            {title}
          </button>
        ))}
      </div>
      <div className="align-actions">
        {id && (
          <button className="button primary" onClick={() => void finishPlacing()}>
            Measure again
          </button>
        )}
        <button className="button" onClick={stopPlacing}>
          Cancel
        </button>
      </div>
    </section>
  )
}
