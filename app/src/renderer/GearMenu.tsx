import { Menu } from './Menu'
import { findElectrodes, setState } from './store'
import { ViewSettings } from './ViewSettings'

const ITEMS = [
  { label: 'Find electrodes', run: findElectrodes },
  { label: 'Diagnostics', run: async () => setState({ sheet: 'diagnostics' }) },
]

export function GearMenu() {
  return (
    <Menu id="gear-menu" label="Settings" items={ITEMS}>
      <ViewSettings />
    </Menu>
  )
}
