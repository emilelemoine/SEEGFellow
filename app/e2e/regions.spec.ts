import { expect } from '@playwright/test'
import { test } from './app'

const JOBS_TIMEOUT_MS = 40_000

test('imported regions name the contacts and give a brain once the T1 is aligned', async ({ page, app, demo }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await app.evaluate(({ dialog }, file) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [file] })
  }, `${demo}-labels.nii.gz`)
  await page.locator('.row').first().click()
  const region = page.locator('.contacts td:nth-child(2)').first()
  await expect(region).toHaveText('–')
  await page.keyboard.press('d')
  const hint = page.getByText('Brain surface appears when')
  await expect(hint).toBeVisible()

  await page.getByRole('button', { name: 'Settings' }).click()
  await page.getByRole('button', { name: 'Import a segmentation file...' }).click()
  await page.getByRole('button', { name: 'Check alignment' }).click()
  await page.getByRole('button', { name: 'Run automatic' }).click()

  await expect(region).toHaveText(/^(left|right) cerebral/, { timeout: JOBS_TIMEOUT_MS })
  await expect(page.locator('.position')).toContainText(await region.innerText())

  await page.keyboard.press('d')
  await expect(page.locator('.overview')).toBeVisible()
  await expect(hint).toHaveCount(0)

  const regionOf4 = page.locator('.contacts td:nth-child(2)').nth(3)
  await expect(regionOf4).toHaveText('right cerebral white matter')
  await page.keyboard.press('r')
  const [from, to] = [4, 5].map((n) => page.locator(`[data-contact="${n}"][data-axis="u"] .hit`))
  await from.first().dragTo(to.first(), { force: true })
  await expect(regionOf4).toHaveText('right cerebral cortex')
  await expect(page.locator('.error-bar')).toHaveCount(0)
})
