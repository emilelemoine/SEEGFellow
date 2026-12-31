import { expect, test } from 'vitest'
import { labelText, lacksContacts, missingFromCt, planIsMisfit } from '../src/renderer/electrodes'
import type { Labels } from '../src/renderer/store'
import type { Case, Contact, Electrode } from '../src/shared/protocol'

const named = (name: string, planned_name: string) => ({ name, planned_name }) as Electrode
const withPlan = (electrodes: Electrode[], ...names: string[]) =>
  ({ electrodes, plan: names.map((name) => ({ name })) }) as Case

test('a plan that names no electrode does not fit, and one that names some does', () => {
  expect(planIsMisfit(withPlan([named('', ''), named('LA', '')], 'A', 'B'))).toBe(true)
  expect(planIsMisfit(withPlan([named('', ''), named('LA', 'A')], 'A', 'B'))).toBe(false)
  expect(planIsMisfit(withPlan([named('', '')]))).toBe(false)
  expect(planIsMisfit(withPlan([], 'A'))).toBe(false)
})

test('a planned electrode is missing until an electrode has its name', () => {
  expect(missingFromCt(withPlan([named('A', 'A'), named('B', '')], 'A', 'B', 'C'))).toEqual(['C'])
})

test('contacts can be spaced evenly while there are few, and only once', () => {
  const electrode = (count: number, ...flags: string[]) =>
    ({ contacts: Array(count).fill({}), flags }) as unknown as Electrode
  expect(lacksContacts(electrode(0, 'few_contacts'))).toBe(true)
  expect(lacksContacts(electrode(4))).toBe(false)
  expect(lacksContacts(electrode(2, 'evenly_spaced'))).toBe(false)
})

test('the name is written once, at the outermost contact in view', () => {
  const contacts = [1, 2, 3, 4].map((number) => ({ number }) as Contact)
  const electrode = { name: 'A', contacts } as Electrode
  const written = (inView: Contact[], labels: Labels) =>
    inView.map((contact) => labelText(electrode, contact, inView, labels))
  expect(written(contacts, 'electrodes')).toEqual(['', '', '', 'A'])
  expect(written(contacts.slice(0, 2), 'electrodes')).toEqual(['', 'A'])
  expect(written(contacts.slice(1, 2), 'electrodes')).toEqual(['A'])
  expect(written(contacts.slice(0, 2), 'contacts')).toEqual(['A1', 'A2'])
  expect(written(contacts.slice(0, 2), 'none')).toEqual(['', ''])
})
