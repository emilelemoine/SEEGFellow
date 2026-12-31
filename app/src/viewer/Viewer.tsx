import type { Scan } from '../shared/protocol'
import { ErrorBar } from '../renderer/ErrorBar'
import { KeyHelp } from '../renderer/KeyHelp'
import { Menu } from '../renderer/Menu'
import { OverlayOpacity } from '../renderer/OverlayControl'
import { Position } from '../renderer/StatusBar'
import { fitHead, setState, showScan, showView, useStore, type View } from '../renderer/store'
import { Views } from '../renderer/Views'
import { ViewSettings } from '../renderer/ViewSettings'
import { ContactTable } from './ContactTable'
import { ElectrodeTable } from './ElectrodeTable'
import { HELP } from './keys'

const VIEWS: { view: View; text: string }[] = [
  { view: 'four', text: 'All' },
  { view: 'axial', text: 'Axial' },
  { view: 'coronal', text: 'Coronal' },
  { view: 'sagittal', text: 'Sagittal' },
  { view: '3d', text: '3D' },
]

/** A finished case, to look at. Nothing in it can be changed. */
export function Viewer() {
  const isHelpShown = useStore((s) => s.sheet === 'keys')
  return (
    <div className="app">
      <TopBar />
      <ErrorBar />
      <main className="main">
        <aside className="side">
          <ElectrodeTable />
          <ContactTable />
        </aside>
        <Views />
      </main>
      <footer className="status-bar">
        <Position />
        <span className="mouse-hint quiet">
          Wheel: slices · Ctrl+wheel: zoom · Shift+drag: move · Right-drag: contrast
        </span>
      </footer>
      {isHelpShown && <KeyHelp sections={HELP} />}
    </div>
  )
}

function TopBar() {
  const name = useStore((s) => s.case?.name)
  const day = useStore((s) => s.exported?.on)
  const view = useStore((s) => s.view)
  return (
    <header className="top-bar">
      <h1 className="viewer-name">{name}</h1>
      <Scans />
      <div className="top-group">
        {VIEWS.map((item) => (
          <button
            key={item.view}
            className="toggle"
            aria-pressed={view === item.view}
            onClick={() => showView(item.view)}
          >
            {item.text}
          </button>
        ))}
        <button className="toggle" title="Bring the head back to the middle (H)" onClick={fitHead}>
          Recentre
        </button>
      </div>
      <div className="top-group top-right">
        <span className="export-day quiet" title="Later changes to the case are not in this file">
          Exported {day}
        </span>
        <Menu id="view-menu" label="View" items={[]}>
          <ViewSettings />
        </Menu>
        <button className="toggle" title="Keys and mouse" onClick={() => setState({ sheet: 'keys' })}>
          ?
        </button>
      </div>
    </header>
  )
}

function Scans() {
  const scans = useStore((s) => s.case?.scans) ?? []
  const shown = useStore((s) => s.shownScan)
  const overlay = useStore((s) => s.overlayScan)
  const others = scans.filter(({ id }) => id !== shown)
  const isUnchecked = ({ id, alignment_checked }: Scan) =>
    !alignment_checked && (id === shown || id === overlay)
  return (
    <div className="top-group">
      {scans.map(({ id, name }) => (
        <button
          key={id}
          className="chip"
          title={name}
          aria-pressed={id === shown}
          onClick={() => showScan(id)}
        >
          <span className="chip-name">{name}</span>
        </button>
      ))}
      {others.length > 0 && (
        <select
          className="overlay-choice"
          aria-label="Overlay"
          value={overlay ?? ''}
          onChange={(event) => {
            setState({ overlayScan: event.target.value || null })
            event.target.blur() // so the keys work again
          }}
        >
          <option value="">No overlay</option>
          {others.map(({ id, name }) => (
            <option key={id} value={id}>
              + {name}
            </option>
          ))}
        </select>
      )}
      {overlay && <OverlayOpacity />}
      {scans.some(isUnchecked) && (
        <span className="unchecked warning" title="Contacts may be off on this scan">
          Alignment not checked
        </span>
      )}
    </div>
  )
}
