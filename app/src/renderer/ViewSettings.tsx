import { type Labels, setState, useStore } from './store'

const LABELS: { value: Labels; text: string }[] = [
  { value: 'none', text: 'None' },
  { value: 'electrodes', text: 'Names' },
  { value: 'contacts', text: 'Contacts' },
]

export function ViewSettings() {
  const labels = useStore((s) => s.labels)
  const pointScale = useStore((s) => s.pointScale)
  const textSize = useStore((s) => s.textSize)
  const brainOpacity = useStore((s) => s.brainOpacity)
  return (
    <div className="view-settings">
      <div className="setting">
        <span>Labels</span>
        <span>
          {LABELS.map(({ value, text }) => (
            <button
              key={value}
              className="toggle"
              title="L"
              aria-pressed={labels === value}
              onClick={() => setState({ labels: value })}
            >
              {text}
            </button>
          ))}
        </span>
      </div>
      <Slider
        label="Point size in 3D"
        range={[0.5, 3, 0.1]}
        value={pointScale}
        onChange={(pointScale) => setState({ pointScale })}
      />
      <Slider
        label="Text size in 3D"
        range={[8, 32, 1]}
        value={textSize}
        onChange={(textSize) => setState({ textSize })}
      />
      <Slider
        label="Brain opacity"
        range={[0, 1, 0.05]}
        value={brainOpacity}
        onChange={(brainOpacity) => setState({ brainOpacity })}
      />
    </div>
  )
}

interface SliderProps {
  label: string
  range: [min: number, max: number, step: number]
  value: number
  onChange(value: number): void
}

function Slider({ label, range: [min, max, step], value, onChange }: SliderProps) {
  return (
    <label className="setting">
      <span>{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(event.target.valueAsNumber)}
        onPointerUp={(event) => event.currentTarget.blur()} // so the keys work again
      />
    </label>
  )
}
