import { expect } from '@playwright/test'
import { test } from './app'

const PROPOSALS_TIMEOUT_MS = 30_000
const DRAG_PX = 12

test('a contact dragged in review is marked as moved, and undo takes it back', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: PROPOSALS_TIMEOUT_MS })

  await page.keyboard.press('r')
  const tick = page.locator('[data-contact="3"][data-axis="u"] .hit').first()
  const box = (await tick.boundingBox())!
  const [x, y] = [box.x + box.width / 2, box.y + box.height / 2]
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + DRAG_PX, y, { steps: 3 })
  await page.mouse.up()

  const marks = page.locator('.contacts td:last-child')
  await expect(marks).toHaveText(['', '', 'm', '', '', ''])

  // Opened again, the view draws the saved contact and not what was dragged.
  await page.keyboard.press('r')
  await expect(tick).toHaveCount(0)
  await page.keyboard.press('r')
  const moved = (await tick.boundingBox())!
  expect(Math.abs(moved.x - box.x - DRAG_PX)).toBeLessThan(1)
  expect(Math.abs(moved.y - box.y)).toBeLessThan(1)

  await page.keyboard.press('ControlOrMeta+z')
  await expect(marks).toHaveText(['', '', '', '', '', ''])
})
