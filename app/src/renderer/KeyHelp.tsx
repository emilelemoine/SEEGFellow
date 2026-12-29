import { Fragment } from 'react'
import { KEYS, MOUSE } from './keys'
import { setState } from './store'

export function KeyHelp() {
  const close = () => setState({ sheet: null })
  return (
    <div className="sheet-backdrop" onClick={close}>
      <section className="sheet key-help" role="dialog" aria-label="Keys and mouse">
        <h2>Keys and mouse</h2>
        <dl>
          {[...KEYS, ...MOUSE].map(({ show, does }) => (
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
