import { findElectrodes } from './store'

const MENU_ID = 'gear-menu'

export function GearMenu() {
  return (
    <>
      <button className="toggle gear" popoverTarget={MENU_ID}>
        Settings
      </button>
      <div id={MENU_ID} popover="auto" className="menu menu-right">
        <button
          popoverTarget={MENU_ID}
          popoverTargetAction="hide"
          onClick={() => void findElectrodes()}
        >
          Find electrodes
        </button>
      </div>
    </>
  )
}
