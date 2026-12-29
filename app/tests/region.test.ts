import { expect, test } from 'vitest'
import type { Case, Point } from '../src/shared/protocol'
import { getState, placeAtCrosshair } from '../src/renderer/store'

test('the place at the crosshair is that of the nearest contact, and only within 2 mm', () => {
  const contact = (number: number, r: number, region: string, location = '') => ({
    number,
    position: [r, 0, 0] as Point,
    source: 'measured',
    region,
    location,
  })
  const contacts = [contact(1, 0, 'left hippocampus'), contact(2, 3.5, 'left cortex', 'amygdala')]
  const opened = { electrodes: [{ id: 'e1', contacts }] } as unknown as Case
  const placeAt = (crosshair: Point) =>
    placeAtCrosshair({ ...getState(), case: opened, crosshair })

  expect(placeAt([1.9, 0, 0])).toBe('amygdala')
  expect(placeAt([1, 0, 0])).toBe('left hippocampus')
  expect(placeAt([0, 2.1, 0])).toBe('')
})
