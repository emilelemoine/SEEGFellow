import { type FocusEvent, type KeyboardEvent, useEffect, useRef, useState } from 'react'
import type { Contact, Electrode } from '../shared/protocol'
import { lacksContacts, SOURCE_MARK } from './electrodes'
import { EvenSpacing } from './EvenSpacing'
import {
  selectContact,
  selectedElectrode,
  setLocation,
  setState,
  startRealigning,
  stepContact,
  t1IsUnaligned,
  useStore,
} from './store'

export function ElectrodeDetail() {
  const electrode = useStore(selectedElectrode)
  const lacksAlignment = useStore((s) => Boolean(s.case?.segmentation) && t1IsUnaligned(s))
  if (!electrode) return null
  const { name } = electrode
  return (
    <section className="detail">
      <header>
        <h2 className={name ? undefined : 'quiet'}>{name || 'unnamed'}</h2>
        <button className="button" title="P" onClick={startRealigning}>
          Realign
        </button>
      </header>
      {lacksContacts(electrode) && <EvenSpacing key={electrode.id} electrode={electrode} />}
      <ContactTable electrode={electrode} />
      {lacksAlignment && <p className="quiet">Align the T1 to see regions.</p>}
    </section>
  )
}

function ContactTable({ electrode }: { electrode: Electrode }) {
  const selected = useStore((s) => s.contactNumber)
  const row = useRef<HTMLTableRowElement>(null)
  useEffect(() => {
    row.current?.scrollIntoView({ block: 'nearest' })
  }, [selected])
  return (
    <table className="contacts">
      <tbody>
        {electrode.contacts.map((contact) => {
          const { number, source } = contact
          const isSelected = number === selected
          return (
            <tr
              key={`${electrode.id} ${number}`}
              ref={isSelected ? row : undefined}
              className={isSelected ? 'selected' : undefined}
              onClick={() => selectContact(contact)}
            >
              <td>{number}</td>
              <td>
                <LocationField
                  electrodeId={electrode.id}
                  contact={contact}
                  isSelected={isSelected}
                  isLast={contact === electrode.contacts.at(-1)}
                />
              </td>
              <td title={source}>{SOURCE_MARK[source]}</td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

interface LocationFieldProps {
  electrodeId: string
  contact: Contact
  isSelected: boolean
  isLast: boolean
}

/** Enter keeps the text and goes to the next contact, leaving the field keeps it, Esc does not. */
function LocationField({ electrodeId, contact, isSelected, isLast }: LocationFieldProps) {
  const { number, location, region } = contact
  const isLocating = useStore((s) => s.locating)
  const [draft, setDraft] = useState<string | null>(null)
  const field = useRef<HTMLInputElement>(null)
  const isReverted = useRef(false)
  useEffect(() => {
    if (isSelected && isLocating) field.current?.focus()
  }, [isSelected, isLocating])

  const start = (event: FocusEvent<HTMLInputElement>) => {
    isReverted.current = false
    setDraft(location)
    setState({ locating: true })
    if (!isSelected) selectContact(contact)
    event.target.select()
  }
  const finish = (event: FocusEvent<HTMLInputElement>) => {
    const typed = event.target.value.trim()
    setDraft(null)
    setState({ locating: false })
    if (!isReverted.current && typed !== location) void setLocation(electrodeId, number, typed)
  }
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    const { key, currentTarget } = event
    if (key === 'Escape') isReverted.current = true
    if (key === 'Escape' || (key === 'Enter' && isLast)) currentTarget.blur()
    else if (key === 'Enter' || key === 'ArrowDown') stepContact(1)
    else if (key === 'ArrowUp') stepContact(-1)
    else return
    event.preventDefault()
  }
  return (
    <input
      ref={field}
      className="location-field"
      aria-label={`Location of contact ${number}`}
      title={location || region || undefined}
      placeholder={region || (isSelected ? 'Type a location' : '–')}
      value={draft ?? location}
      onChange={(event) => setDraft(event.target.value)}
      onFocus={start}
      onBlur={finish}
      onKeyDown={onKeyDown}
    />
  )
}
