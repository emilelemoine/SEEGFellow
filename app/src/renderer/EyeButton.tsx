import { toggleHidden, useStore } from './store'

/** Hides an electrode in the views, or shows it again. */
export function EyeButton({ electrodeId }: { electrodeId: string }) {
  const isHidden = useStore((s) => s.hidden.has(electrodeId))
  return (
    <button
      className={isHidden ? 'eye off' : 'eye'}
      aria-label={isHidden ? 'Show' : 'Hide'}
      aria-pressed={!isHidden}
      title={isHidden ? 'Show in the views' : 'Hide in the views'}
      onClick={(event) => {
        event.stopPropagation()
        toggleHidden(electrodeId)
      }}
    >
      <svg viewBox="0 0 16 16" width="14" height="14">
        <path d="M1 8q7-9 14 0q-7 9-14 0z" />
        <circle cx="8" cy="8" r="2" />
      </svg>
    </button>
  )
}
