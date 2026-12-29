import type { Scan } from '../shared/protocol'
import { CaseMenu } from './CaseMenu'
import { GearMenu } from './GearMenu'
import { setState, showScan, toggleOverlay, useStore, type View } from './store'

const VIEWS: { key: string; view: View; title: string }[] = [
  { key: 'A', view: 'axial', title: 'Axial' },
  { key: 'C', view: 'coronal', title: 'Coronal' },
  { key: 'S', view: 'sagittal', title: 'Sagittal' },
]

export function TopBar() {
  const scans = useStore((s) => s.case?.scans)
  const view = useStore((s) => s.view)
  return (
    <header className="top-bar">
      <CaseMenu />
      <div className="top-group">
        {scans?.map((scan) => (
          <ScanChip key={scan.id} scan={scan} />
        ))}
      </div>
      <div className="top-group">
        {VIEWS.map((item) => (
          <button
            key={item.key}
            className="toggle"
            title={item.title}
            aria-pressed={view === item.view}
            onClick={() => setState({ view: item.view })}
          >
            {item.key}
          </button>
        ))}
        <button className="toggle" title="3D" disabled>
          D
        </button>
      </div>
      <div className="top-group top-right">
        <GearMenu />
      </div>
    </header>
  )
}

function ScanChip({ scan }: { scan: Scan }) {
  const isShown = useStore((s) => s.shownScan === scan.id)
  const isOverlay = useStore((s) => s.overlayScan === scan.id)
  return (
    <button
      className={isOverlay ? 'chip overlay' : 'chip'}
      title={isOverlay ? 'Laid over the shown scan' : undefined}
      aria-pressed={isShown}
      onClick={(event) => (event.shiftKey ? toggleOverlay(scan.id) : showScan(scan.id))}
    >
      {scan.name}
      {!scan.alignment_checked && <span className="amber-dot" title="Alignment not accepted" />}
    </button>
  )
}
