import { areHidden, toggleHidden, useStore } from './store'

interface EyeButtonProps {
  electrodeIds: string[]
  /** What they are, when it is not the electrode of the row. */
  what?: string
}

/** Hides electrodes in the views, or shows them again. */
export function EyeButton({ electrodeIds, what }: EyeButtonProps) {
  const isHidden = useStore((s) => areHidden(s, electrodeIds))
  const label = [isHidden ? 'Show' : 'Hide', what].filter(Boolean).join(' ')
  return (
    <button
      className={isHidden ? 'eye off' : 'eye'}
      aria-label={label}
      aria-pressed={!isHidden}
      title={`${label} in the views`}
      onClick={(event) => {
        event.stopPropagation()
        toggleHidden(electrodeIds)
      }}
    >
      <svg viewBox="0 0 16 16" width="14" height="14">
        <path d="M1 8q7-9 14 0q-7 9-14 0z" />
        <circle cx="8" cy="8" r="2" />
        {isHidden && <path d="M3 14L13 2" />}
      </svg>
    </button>
  )
}
