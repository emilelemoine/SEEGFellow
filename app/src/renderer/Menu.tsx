import type { CSSProperties, MouseEvent, ReactNode } from 'react'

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

/** For a button that is pressed while typing: the keyboard stays with the text field. */
export function keepFocus(event: MouseEvent): void {
  event.preventDefault()
}

/** Opens a menu for a right-click. */
export function showContextMenu(event: MouseEvent, menu: HTMLElement | null): void {
  event.preventDefault()
  const open = () => menu?.showPopover()
  // On a Mac the button is still down here, and letting it go would close the menu.
  if (event.buttons === 0) open()
  else window.addEventListener('pointerup', () => setTimeout(open), { once: true })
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
