import { Fragment } from 'react'
import { setState } from './store'

/** A sheet with what each key, or move of the mouse, does. */
export function KeyHelp({ rows }: { rows: { show: string; does: string }[] }) {
  const close = () => setState({ sheet: null })
  return (
    <div className="sheet-backdrop" onClick={close}>
      <section className="sheet key-help" role="dialog" aria-label="Keys and mouse">
        <h2>Keys and mouse</h2>
        <dl>
          {rows.map(({ show, does }) => (
            <Fragment key={show + does}>
              <dt>{show}</dt>
              <dd>{does}</dd>
            </Fragment>
          ))}
        </dl>
      </section>
    </div>
  )
}
