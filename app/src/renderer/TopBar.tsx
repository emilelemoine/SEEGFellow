import { AddScan } from './AddScan'
import { CaseMenu } from './CaseMenu'
import { GearMenu } from './GearMenu'
import { OverlayControl } from './OverlayControl'
import { ScanChip } from './ScanChip'
import { showView, showWholeHead, toggleReview, useStore, type View } from './store'

const VIEWS: { key: string; view: View; title: string }[] = [
  { key: 'A', view: 'axial', title: 'Axial' },
  { key: 'C', view: 'coronal', title: 'Coronal' },
  { key: 'S', view: 'sagittal', title: 'Sagittal' },
]

export function TopBar() {
  const scans = useStore((s) => s.case?.scans)
  const view = useStore((s) => s.view)
  const isReview = useStore((s) => s.mode === 'review')
  const slicePlane = useStore((s) => s.slicePlane)
  const plane = isReview ? slicePlane : view
  return (
    <header className="top-bar">
      <CaseMenu />
      <div className="top-group">
        {scans?.map((scan) => (
          <ScanChip key={scan.id} scan={scan} />
        ))}
        <AddScan />
        <OverlayControl />
      </div>
      <div className="top-group">
        {VIEWS.map((item) => (
          <button
            key={item.key}
            className="toggle"
            title={item.title}
            aria-pressed={plane === item.view}
            onClick={() => showView(item.view)}
          >
            {item.key}
          </button>
        ))}
        <button
          className="toggle"
          title="Whole head"
          aria-pressed={view === '3d'}
          onClick={showWholeHead}
        >
          D
        </button>
        <button
          className="toggle"
          title="Along the electrode"
          aria-pressed={view === 'along'}
          onClick={() => showView('along')}
        >
          E
        </button>
      </div>
      <div className="top-group top-right">
        <button className="toggle" title="R" aria-pressed={isReview} onClick={toggleReview}>
          Review
        </button>
        <GearMenu />
      </div>
    </header>
  )
}
