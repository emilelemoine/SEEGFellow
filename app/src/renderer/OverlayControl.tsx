import { setState, toggleCtOverlay, useStore } from './store'

export function OverlayControl() {
  const isOn = useStore((s) => s.overlayScan !== null)
  return (
    <>
      <button
        className="toggle"
        title="Lay the CT over the T1 (O)"
        aria-pressed={isOn}
        onClick={toggleCtOverlay}
      >
        Overlay
      </button>
      {isOn && <OverlayOpacity />}
    </>
  )
}

export function OverlayOpacity() {
  const opacity = useStore((s) => s.overlayOpacity)
  return (
    <input
      className="overlay-opacity"
      type="range"
      min={0}
      max={1}
      step={0.05}
      value={opacity}
      aria-label="Overlay opacity"
      title="Overlay opacity (, and .)"
      onChange={(event) => setState({ overlayOpacity: Number(event.target.value) })}
      onPointerUp={(event) => event.currentTarget.blur()} // so the keys work again
    />
  )
}
