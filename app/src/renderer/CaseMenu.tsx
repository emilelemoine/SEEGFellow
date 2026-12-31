import { closeCase, exportViewer, pickAndOpenCase, setState, useStore } from './store'

const MENU_ID = 'case-menu'
const ITEMS = [
  { label: 'New case', run: () => setState({ sheet: 'new-case' }) },
  { label: 'Open case', run: () => void pickAndOpenCase() },
  { label: 'Export viewer...', run: () => void exportViewer() },
  { label: 'Close case', run: () => void closeCase() },
]

export function CaseMenu() {
  const name = useStore((s) => s.case?.name)
  return (
    <>
      <button className="case-name" popoverTarget={MENU_ID}>
        {name}
      </button>
      <div id={MENU_ID} popover="auto" className="menu menu-left">
        {ITEMS.map(({ label, run }) => (
          <button key={label} popoverTarget={MENU_ID} popoverTargetAction="hide" onClick={run}>
            {label}
          </button>
        ))}
      </div>
    </>
  )
}
