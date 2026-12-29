import { type CSSProperties, type MouseEvent, useRef } from 'react'
import type { Scan } from '../shared/protocol'
import { removeScan, showScan, startAligning, toggleOverlay, useStore } from './store'

export function ScanChip({ scan }: { scan: Scan }) {
  const isShown = useStore((s) => s.shownScan === scan.id)
  const isOverlay = useStore((s) => s.overlayScan === scan.id)
  const menu = useRef<HTMLDivElement>(null)
  const menuId = `scan-menu-${scan.id}`
  const anchor = `--scan-${scan.id}`

  const openMenu = (event: MouseEvent) => {
    event.preventDefault()
    const open = () => menu.current?.showPopover()
    // On a Mac the button is still down here, and letting it go would close the menu.
    if (event.buttons === 0) open()
    else window.addEventListener('pointerup', () => setTimeout(open), { once: true })
  }
  return (
    <>
      <button
        className={isOverlay ? 'chip overlay' : 'chip'}
        style={{ anchorName: anchor } as CSSProperties}
        title={isOverlay ? `${scan.name}, laid over the shown scan` : scan.name}
        aria-pressed={isShown}
        onClick={(event) => (event.shiftKey ? toggleOverlay(scan.id) : showScan(scan.id))}
        onContextMenu={scan.kind === 'ct' ? undefined : openMenu}
      >
        <span className="chip-name">{scan.name}</span>
      </button>
      {scan.kind === 'other' && !scan.alignment_checked && (
        <button
          className="toggle todo"
          title={`The alignment of ${scan.name} is not accepted yet`}
          onClick={() => startAligning(scan.id)}
        >
          Check alignment
        </button>
      )}
      {scan.kind !== 'ct' && (
        <div
          ref={menu}
          id={menuId}
          popover="auto"
          className="menu menu-scan"
          style={{ positionAnchor: anchor } as CSSProperties}
        >
          <button
            popoverTarget={menuId}
            popoverTargetAction="hide"
            onClick={() => startAligning(scan.id)}
          >
            Check alignment
          </button>
          {scan.kind === 'other' && (
            <button
              popoverTarget={menuId}
              popoverTargetAction="hide"
              onClick={() => void removeScan(scan.id)}
            >
              Remove
            </button>
          )}
        </div>
      )}
    </>
  )
}
