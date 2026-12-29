import { addScan } from './store'

const MENU_ID = 'add-scan-menu'
const ITEMS = [
  { label: 'File...', pick: () => window.seeg.pickFile() },
  { label: 'DICOM folder...', pick: () => window.seeg.pickFolder() },
]

export function AddScan() {
  const add = async (pick: () => Promise<string | null>) => {
    const path = await pick()
    if (path) await addScan(path)
  }
  return (
    <>
      <button className="chip add-scan" title="Add a scan" popoverTarget={MENU_ID}>
        +
      </button>
      <div id={MENU_ID} popover="auto" className="menu menu-add-scan">
        {ITEMS.map(({ label, pick }) => (
          <button
            key={label}
            popoverTarget={MENU_ID}
            popoverTargetAction="hide"
            onClick={() => void add(pick)}
          >
            {label}
          </button>
        ))}
      </div>
    </>
  )
}
