import type { KeyboardEvent } from 'react'
import { countText, highestNumber } from './electrodes'
import {
  type ElectrodeChange,
  refitElectrode,
  selectedElectrode,
  updateElectrode,
  useStore,
} from './store'

/** How the contacts of the selected electrode were measured, and measuring them again. */
export function ElectrodeMeasurement() {
  const electrode = useStore(selectedElectrode)
  if (!electrode) return null
  const { id, name, spacing_mm, count_hint, spacing_hint_mm, flags } = electrode
  const change = (values: ElectrodeChange) => void updateElectrode(id, values)

  return (
    <section className="measurement" aria-label="Measurement">
      <h2 className={name ? undefined : 'quiet'}>{name || 'unnamed'}</h2>
      <p>{countText(electrode)}</p>
      <p>{spacing_mm === null ? 'spacing unknown' : `spacing ${spacing_mm.toFixed(1)} mm`}</p>
      <NumberField
        key={`count ${id} ${count_hint}`}
        label="Contacts"
        step={1}
        value={count_hint}
        onChange={(count_hint) => change({ count_hint })}
      />
      <NumberField
        key={`spacing ${id} ${spacing_hint_mm}`}
        label="Spacing (mm)"
        step={0.1}
        value={spacing_hint_mm}
        onChange={(spacing_hint_mm) => change({ spacing_hint_mm })}
      />
      {flags.includes('count_mismatch') && (
        <p className="warning">
          You typed {count_hint}, the CT shows {highestNumber(electrode)}.
        </p>
      )}
      <button className="button" onClick={() => void refitElectrode(id, true)}>
        Refit
      </button>
      <p className="quiet refit-note">
        Measures again. Contacts you moved or added are kept; contacts you deleted come back; the
        reviewed mark is cleared.
      </p>
    </section>
  )
}

interface NumberFieldProps {
  label: string
  step: number
  value: number | null
  onChange(value: number | null): void
}

function NumberField({ label, step, value, onChange }: NumberFieldProps) {
  const finish = (input: HTMLInputElement) => {
    const typed = input.value === '' ? null : input.valueAsNumber
    if (typed !== value) onChange(typed)
  }
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'Escape') event.currentTarget.value = String(value ?? '')
    if (event.key === 'Enter' || event.key === 'Escape') event.currentTarget.blur()
  }
  return (
    <label className="number-field">
      <span>{label}</span>
      <input
        className="text-field"
        type="number"
        min={step}
        step={step}
        defaultValue={value ?? ''}
        onKeyDown={onKeyDown}
        onBlur={(event) => finish(event.target)}
      />
    </label>
  )
}
