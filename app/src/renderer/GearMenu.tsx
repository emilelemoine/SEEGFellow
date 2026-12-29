import { Menu } from './Menu'
import { findElectrodes } from './store'
import { ViewSettings } from './ViewSettings'

const ITEMS = [{ label: 'Find electrodes', run: findElectrodes }]

export function GearMenu() {
  return (
    <Menu id="gear-menu" label="Settings" items={ITEMS}>
      <ViewSettings />
    </Menu>
  )
}
