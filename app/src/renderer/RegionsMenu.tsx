import { Menu } from './Menu'
import { findRegions, pickAndImportRegions, useStore } from './store'

const JOBS = ['regions', 'import_regions']
const ITEMS = [
  { label: 'Run SynthSeg', run: findRegions },
  { label: 'Import a segmentation file...', run: pickAndImportRegions },
]

export function RegionsMenu() {
  const isMissing = useStore((s) => !s.case?.segmentation)
  const isRunning = useStore((s) => s.jobs.some((job) => JOBS.includes(job.name)))
  const label = isRunning ? 'Regions...' : 'Regions'
  return <Menu id="regions-menu" label={label} isTodo={isMissing} items={ITEMS} />
}
