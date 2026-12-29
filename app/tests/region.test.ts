import { expect, test } from 'vitest'
import type { Case, Point } from '../src/shared/protocol'
import { getState, regionAtCrosshair } from '../src/renderer/store'

test('the region at the crosshair is that of the nearest contact, and only within 2 mm', () => {
  const contact = (number: number, r: number, region: string) => ({
    number,
    position: [r, 0, 0] as Point,
    source: 'measured',
    region,
  })
  const contacts = [contact(1, 0, 'left hippocampus'), contact(2, 3.5, 'left amygdala')]
  const opened = { electrodes: [{ id: 'e1', contacts }] } as unknown as Case
  const regionAt = (crosshair: Point) =>
    regionAtCrosshair({ ...getState(), case: opened, crosshair })

  expect(regionAt([1.9, 0, 0])).toBe('left amygdala')
  expect(regionAt([0, 2.1, 0])).toBe('')
})
