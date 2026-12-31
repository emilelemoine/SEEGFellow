import type { DragEvent } from 'react'
import type { Side } from '../shared/protocol'
import { EyeButton } from './EyeButton'
import { useStore } from './store'

interface SideHeadingProps {
  side: Side
  title: string
  onDragOver?(event: DragEvent): void
}

/** The name of a side in the list, with an eye for all of its electrodes. */
export function SideHeading({ side, title, onDragOver }: SideHeadingProps) {
  const electrodes = useStore((s) => s.case?.electrodes) ?? []
  const ids = electrodes.filter((electrode) => electrode.side === side).map(({ id }) => id)
  return (
    <header className="side-heading" onDragOver={onDragOver}>
      <h2>{title}</h2>
      {ids.length > 0 && <EyeButton electrodeIds={ids} what={`all on the ${side}`} />}
    </header>
  )
}
