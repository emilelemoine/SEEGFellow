import { findElectrodes, findRegions, pickAndImportRegions } from './store'
import { ViewSettings } from './ViewSettings'

const MENU_ID = 'gear-menu'
const ITEMS = [
  { label: 'Find electrodes', run: findElectrodes },
  { label: 'Import a segmentation file...', run: pickAndImportRegions },
  { label: 'Run brain regions', run: findRegions },
]

export function GearMenu() {
  return (
    <>
      <button className="toggle gear" popoverTarget={MENU_ID}>
        Settings
      </button>
      <div id={MENU_ID} popover="auto" className="menu menu-right">
        <ViewSettings />
        {ITEMS.map(({ label, run }) => (
          <button
            key={label}
            popoverTarget={MENU_ID}
            popoverTargetAction="hide"
            onClick={() => void run()}
          >
            {label}
          </button>
        ))}
      </div>
    </>
  )
}
