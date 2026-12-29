import type { CSSProperties, ReactNode } from 'react'

interface MenuItem {
  label: string
  run(): Promise<void>
}

interface MenuProps {
  id: string
  label: string
  isTodo?: boolean
  items: MenuItem[]
  /** Shown above the items. */
  children?: ReactNode
}

/** A button of the top bar that opens a menu under it. */
export function Menu({ id, label, isTodo = false, items, children }: MenuProps) {
  const anchor = `--${id}`
  return (
    <>
      <button
        className={isTodo ? 'toggle todo' : 'toggle'}
        style={{ anchorName: anchor } as CSSProperties}
        popoverTarget={id}
      >
        {label}
      </button>
      <div
        id={id}
        popover="auto"
        className="menu menu-right"
        style={{ positionAnchor: anchor } as CSSProperties}
      >
        {children}
        {items.map((item) => (
          <button
            key={item.label}
            popoverTarget={id}
            popoverTargetAction="hide"
            onClick={() => void item.run()}
          >
            {item.label}
          </button>
        ))}
      </div>
    </>
  )
}
