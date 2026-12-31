import { expect, type Page } from '@playwright/test'
import { test } from './app'

const PROPOSALS_TIMEOUT_MS = 40_000
const PLACE = [0.45, 0.4] as const

test('the eye of a side hides its electrodes, and shows them again', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: PROPOSALS_TIMEOUT_MS })
  const left = page.getByRole('region', { name: 'Left', exact: true })
  const shown = (side: string) =>
    page
      .getByRole('region', { name: side, exact: true })
      .locator('.row .eye')
      .evaluateAll((eyes) => eyes.map((eye) => eye.getAttribute('aria-pressed')))

  await left.locator('.row .eye').first().click()
  expect(await shown('Left')).toEqual(['false', 'true'])
  await left.getByRole('button', { name: 'Hide all on the left' }).click()
  expect(await shown('Left')).toEqual(['false', 'false'])
  expect(await shown('Right')).toEqual(['true', 'true'])
  await page.keyboard.press('g')
  await expect(page.getByText('Drawing the head...')).toHaveCount(0)
  await page.screenshot({ path: test.info().outputPath('left-hidden.png') })

  await left.getByRole('button', { name: 'Show all on the left' }).click()
  expect(await shown('Left')).toEqual(['true', 'true'])
})

async function clickAt(page: Page): Promise<string> {
  const box = (await page.locator('.slice-view').boundingBox())!
  await page.mouse.click(box.x + PLACE[0] * box.width, box.y + PLACE[1] * box.height)
  return page.locator('.position').innerText()
}

test('H brings the head back after moving and zooming', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: PROPOSALS_TIMEOUT_MS })
  await page.keyboard.press('a')
  const before = await clickAt(page)

  await page.keyboard.down('Shift')
  await page.mouse.down()
  await page.mouse.move(700, 600, { steps: 4 })
  await page.mouse.up()
  await page.keyboard.up('Shift')
  await page.keyboard.down('Control')
  await page.mouse.wheel(0, -200)
  await page.keyboard.up('Control')
  expect(await clickAt(page)).not.toBe(before)

  await page.keyboard.press('h')
  expect(await clickAt(page)).toBe(before)
})

test('the help lists the keys by the steps of the work', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: PROPOSALS_TIMEOUT_MS })
  await page.keyboard.press('?')
  const help = page.getByRole('dialog', { name: 'Keys and mouse' })
  await expect(help.locator('h3')).toHaveCount(9)
  await expect(help.getByRole('region', { name: '6. Review the contacts' })).toContainText('Shift+F')
  await page.screenshot({ path: test.info().outputPath('help.png') })
})
