import { expect, type Page } from '@playwright/test'
import { test } from './app'

const PROPOSALS_TIMEOUT_MS = 30_000

/** Clicks across the head until another electrode than the first is selected. */
async function clickAnotherElectrode(page: Page): Promise<void> {
  const box = (await page.locator('.overview').boundingBox())!
  const first = page.locator('.row').first()
  for (let y = 0.2; y < 0.8; y += 0.03) {
    for (let x = 0.2; x < 0.8; x += 0.05) {
      await page.mouse.click(box.x + x * box.width, box.y + y * box.height)
      if (!(await first.getAttribute('class'))!.includes('selected')) return
    }
  }
}

test('in review, a click in the head selects that electrode, and D enlarges the head', async ({
  page,
}) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: PROPOSALS_TIMEOUT_MS })
  await page.keyboard.press('r')
  await expect(page.getByText('Drawing the head...')).toHaveCount(0)
  await expect(page.locator('.row').first()).toHaveClass(/selected/)

  await clickAnotherElectrode(page)
  await expect(page.locator('.row.selected')).toHaveCount(1)
  await expect(page.locator('.row').first()).not.toHaveClass(/selected/)

  await page.keyboard.press('d')
  await expect(page.locator('.along-view')).toHaveCount(0)
  await page.keyboard.press('d')
  await expect(page.locator('.along-view.review')).toHaveCount(1)
})
