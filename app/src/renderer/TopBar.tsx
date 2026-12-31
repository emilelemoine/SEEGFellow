import { AddScan } from './AddScan'
import { CaseMenu } from './CaseMenu'
import { GearMenu } from './GearMenu'
import { keepFocus } from './Menu'
import { OverlayControl } from './OverlayControl'
import { RegionsMenu } from './RegionsMenu'
import { ScanChip } from './ScanChip'
import {
  fitHead,
  showView,
  showWholeHead,
  toggleAligningT1,
  toggleReview,
  useStore,
  type View,
} from './store'

const VIEWS: { key: string; view: View; title: string }[] = [
  { key: 'A', view: 'axial', title: 'Axial' },
  { key: 'C', view: 'coronal', title: 'Coronal' },
  { key: 'S', view: 'sagittal', title: 'Sagittal' },
  { key: 'G', view: 'four', title: 'All three slices and the whole head' },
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
      <div className="top-group" onMouseDown={keepFocus}>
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
        <button className="toggle" title="Bring the head back to the middle" onClick={fitHead}>
          H
        </button>
      </div>
      <div className="top-group top-right">
        <AlignButton />
        <RegionsMenu />
        <button className="toggle" title="R" aria-pressed={isReview} onClick={toggleReview}>
          Review
        </button>
        <GearMenu />
      </div>
    </header>
  )
}

/** Of the T1. Other scans have their own button beside their name. */
function AlignButton() {
  const isAligning = useStore((s) => s.mode === 'align' && s.alignScan === 't1')
  const isAccepted = useStore((s) =>
    s.case?.scans.some((scan) => scan.kind === 't1' && scan.alignment_checked),
  )
  return (
    <button
      className={isAccepted ? 'toggle' : 'toggle todo'}
      title={isAccepted ? 'Align the T1 to the CT' : 'The alignment of the T1 is not accepted yet'}
      aria-pressed={isAligning}
      onClick={toggleAligningT1}
    >
      Align
    </button>
  )
}
