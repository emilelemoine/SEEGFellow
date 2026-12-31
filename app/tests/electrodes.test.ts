import { expect, test } from 'vitest'
import { lacksContacts, missingFromCt, planIsMisfit } from '../src/renderer/electrodes'
import type { Case, Electrode } from '../src/shared/protocol'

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
