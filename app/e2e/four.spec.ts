import { expect, type Page } from '@playwright/test'
import { test } from './app'

const PROPOSALS_TIMEOUT_MS = 40_000
/** The demo CT is tilted: a move along one of its axes goes 0.46 times as far sideways. */
const MAX_TILT = 0.5

/** R, A and S of the crosshair in mm, as the status bar shows them. */
async function crosshair(page: Page): Promise<number[]> {
  const texts = await page.locator('.position > span').allTextContents()
  return texts.slice(0, 3).map((text) => Number(text.slice(2)))
}

test('each slice of the four-part view moves the crosshair within its own plane', async ({
  page,
}) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: PROPOSALS_TIMEOUT_MS })
  await page.locator('.row').first().click()
  await page.keyboard.press('g')
  await expect(page.locator('.overview')).toBeVisible()
  await expect(page.getByText('Drawing the head...')).toHaveCount(0)
  const box = (await page.locator('.slice-view').boundingBox())!
  const at = (x: number, y: number) => [box.x + x * box.width, box.y + y * box.height] as const
  let last = await crosshair(page)
  const moved = async () => {
    const now = await crosshair(page)
    const change = now.map((mm, axis) => Math.abs(mm - last[axis]))
    last = now
    return change
  }

  await page.mouse.click(...at(0.72, 0.72))
  const [right, anterior, superior] = await moved()
  expect(right).toBeLessThan(MAX_TILT * Math.hypot(anterior, superior))

  await page.mouse.move(...at(0.25, 0.75))
  for (let turn = 0; turn < 6; turn++) await page.mouse.wheel(0, 80)
  const travelled = async () => Math.abs((await crosshair(page))[1] - last[1])
  await expect.poll(travelled).toBeGreaterThan(5)
  const through = await moved()
  expect(Math.hypot(through[0], through[2])).toBeLessThan(MAX_TILT * through[1])
})
