import { useEffect, useRef } from 'react'
import type { Electrode } from '../shared/protocol'
import { electrodeColor, SIDES } from '../renderer/electrodes'
import { SideHeading } from '../renderer/SideHeading'
import { EyeButton } from '../renderer/EyeButton'
import { selectElectrode, useStore } from '../renderer/store'

export function ElectrodeTable() {
  const electrodes = useStore((s) => s.case?.electrodes) ?? []
  return (
    <div className="electrode-list">
      {SIDES.map(({ side, title }) => (
        <section key={side} aria-label={title}>
          <SideHeading side={side} title={title} />
          <ul>
            {electrodes
              .filter((electrode) => electrode.side === side)
              .map((electrode) => (
                <Row key={electrode.id} electrode={electrode} />
              ))}
          </ul>
        </section>
      ))}
    </div>
  )
}

function Row({ electrode }: { electrode: Electrode }) {
  const { id, name, contacts } = electrode
  const isSelected = useStore((s) => s.electrodeId === id)
  const row = useRef<HTMLLIElement>(null)
  useEffect(() => {
    if (isSelected) row.current?.scrollIntoView({ block: 'nearest' })
  }, [isSelected])
  return (
    <li
      ref={row}
      className={isSelected ? 'row selected' : 'row'}
      onClick={() => selectElectrode(id)}
    >
      <span className="dot" style={{ background: `var(${electrodeColor(electrode)})` }} />
      <button className={name ? 'row-name' : 'row-name quiet'}>{name || 'unnamed'}</button>
      <span className="row-count">{contacts.length}</span>
      <EyeButton electrodeIds={[id]} />
    </li>
  )
}
