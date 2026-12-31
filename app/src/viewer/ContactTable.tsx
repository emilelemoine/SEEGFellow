import { useEffect, useRef } from 'react'
import { placeText } from '../renderer/electrodes'
import { selectContact, selectedElectrode, useStore } from '../renderer/store'

/** The contacts of the selected electrode, and where each one is. */
export function ContactTable() {
  const electrode = useStore(selectedElectrode)
  const selected = useStore((s) => s.contactNumber)
  const row = useRef<HTMLTableRowElement>(null)
  useEffect(() => {
    row.current?.scrollIntoView({ block: 'nearest' })
  }, [selected])
  if (!electrode) return null
  const { id, name, contacts } = electrode
  return (
    <section className="detail">
      <h2 className={name ? undefined : 'quiet'}>{name || 'unnamed'}</h2>
      <table className="contacts">
        <tbody>
          {contacts.map((contact) => {
            const { number, source } = contact
            const isSelected = number === selected
            const place = placeText(contact)
            return (
              <tr
                key={`${id} ${number}`}
                ref={isSelected ? row : undefined}
                className={isSelected ? 'selected' : undefined}
                onClick={() => selectContact(contact)}
              >
                <td>{number}</td>
                <td className="contact-place" title={place || undefined}>
                  {place || '–'}
                </td>
                <td title={source === 'estimated' ? 'Position estimated, not seen in the CT' : undefined}>
                  {source === 'estimated' && 'e'}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </section>
  )
}
