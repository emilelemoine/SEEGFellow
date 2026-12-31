import { Fragment } from 'react'
import { setState } from './store'

export interface HelpRow {
  show: string
  does: string
}

export interface HelpSection {
  title: string
  note?: string
  rows: HelpRow[]
}

/** A sheet with what each key, or move of the mouse, does. */
export function KeyHelp({ sections }: { sections: HelpSection[] }) {
  const close = () => setState({ sheet: null })
  return (
    <div className="sheet-backdrop" onClick={close}>
      <section className="sheet key-help" role="dialog" aria-label="Keys and mouse">
        <h2>Keys and mouse</h2>
        {sections.map(({ title, note, rows }) => (
          <section key={title} aria-label={title}>
            <h3>{title}</h3>
            {note && <p className="quiet">{note}</p>}
            <dl>
              {rows.map(({ show, does }) => (
                <Fragment key={show + does}>
                  <dt>{show}</dt>
                  <dd>{does}</dd>
                </Fragment>
              ))}
            </dl>
          </section>
        ))}
      </section>
    </div>
  )
}
