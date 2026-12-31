/** Electrodes in words and colours. */

import type { Case, Contact, Electrode, Flag, Side } from '../shared/protocol'
import type { Labels } from './store'

const PALETTE_SIZE = 12
/** With fewer the engine warns, and lets the contacts be spaced evenly instead. */
const MIN_CONTACTS = 4

/** In the order of the list. */
export const SIDES: { side: Side; title: string }[] = [
  { side: 'left', title: 'Left' },
  { side: 'right', title: 'Right' },
]

/** Follows the id, so an electrode keeps its colour when others are deleted. */
export function electrodeColor(electrode: Electrode): string {
  const serial = Number(electrode.id.slice(1))
  return `--electrode-${((serial - 1) % PALETTE_SIZE) + 1}`
}

/** What the CT shows; the user may have changed the numbers since. */
export function highestNumber(electrode: Electrode): number {
  return electrode.contacts.at(-1)?.number ?? 0
}

export function flagText(flag: Flag, electrode: Electrode): string {
  switch (flag) {
    case 'gap':
      return 'a contact was estimated in a gap'
    case 'merged':
      return 'contacts were estimated inside merged metal'
    case 'uneven_spacing':
      return 'uneven spacing'
    case 'count_mismatch':
      return `typed count ${electrode.count_hint}, CT shows ${highestNumber(electrode)}`
    case 'few_contacts':
      return 'fewer than 4 contacts'
    case 'evenly_spaced':
      return 'the CT does not show the contacts; they were spaced evenly'
    case 'near_other':
      return 'another electrode is within 2 mm'
  }
}

export function lacksContacts({ contacts, flags }: Electrode): boolean {
  return contacts.length < MIN_CONTACTS && !flags.includes('evenly_spaced')
}

/** A plan that fits names at least a few of the electrodes. */
export function planIsMisfit({ plan, electrodes }: Case): boolean {
  return (
    plan.length > 0 &&
    electrodes.length > 0 &&
    electrodes.every((electrode) => !electrode.planned_name)
  )
}

/** The planned electrodes that no electrode in the CT is, by either of its names. */
export function missingFromCt({ plan, electrodes }: Case): string[] {
  const present = new Set(electrodes.flatMap(({ name, planned_name }) => [name, planned_name]))
  return plan.map(({ name }) => name).filter((name) => !present.has(name))
}

export function countText({ contacts }: Electrode): string {
  const kinds = (['measured', 'estimated', 'manual'] as const)
    .map((source) => ({ source, count: contacts.filter((c) => c.source === source).length }))
    .filter(({ count }) => count > 0)
    .map(({ source, count }) => `${count} ${source}`)
  const total = `${contacts.length} ${contacts.length === 1 ? 'contact' : 'contacts'}`
  return kinds.length > 0 ? `${total} (${kinds.join(', ')})` : total
}

/** Where the contact is, in the user's words if there are any. */
export function placeText({ location, region }: Contact): string {
  return location || region
}

/** The place in front of row `at` of a side, counted without the electrode that moves. */
export function placeAmongOthers(peers: Electrode[], id: string, at: number): number {
  return peers.slice(0, at).filter((electrode) => electrode.id !== id).length
}

/** What is written beside a contact; an electrode's name only at the outermost one in view. */
export function labelText(
  electrode: Electrode,
  contact: Contact,
  inView: Contact[],
  labels: Labels,
): string {
  if (labels === 'contacts') return `${electrode.name}${contact.number}`
  const isOutermost = contact === inView.at(-1)
  return labels === 'electrodes' && isOutermost ? electrode.name : ''
}

export const SOURCE_MARK: Record<Contact['source'], string> = {
  measured: '',
  estimated: 'e',
  manual: 'm',
}
