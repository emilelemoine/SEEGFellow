import { type FormEvent, useState } from 'react'
import type { Electrode } from '../shared/protocol'
import { spaceEvenly } from './store'

const MIN_EVEN_CONTACTS = 2

/** For an electrode whose contacts the CT does not show. */
export function EvenSpacing({ electrode: { id, count_hint } }: { electrode: Electrode }) {
  const [count, setCount] = useState(count_hint?.toString() ?? '')
  const onSubmit = (event: FormEvent) => {
    event.preventDefault()
    void spaceEvenly(id, Number(count))
  }
  return (
    <form className="even-spacing" onSubmit={onSubmit}>
      <p className="quiet">
        The CT shows fewer than 4 contacts here. Realign the electrode, or space its contacts evenly
        between its two ends. They are marked as estimated.
      </p>
      <label className="number-field">
        <span>Contacts</span>
        <input
          className="text-field"
          type="number"
          required
          min={MIN_EVEN_CONTACTS}
          step={1}
          value={count}
          onChange={(event) => setCount(event.target.value)}
        />
      </label>
      <button className="button">Space evenly</button>
    </form>
  )
}
