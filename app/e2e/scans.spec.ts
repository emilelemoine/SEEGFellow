import { expect } from '@playwright/test'
import { join } from 'node:path'
import { test } from './app'

const JOBS_TIMEOUT_MS = 40_000

test('a third scan is added, laid over the T1, aligned and removed', async ({ page, app, demo }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await app.evaluate(({ dialog }, file) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [file] })
  }, join(demo, 'scans', 't1.nii.gz'))

  await page.getByTitle('Add a scan').click()
  await page.getByRole('button', { name: 'File...' }).click()
  const added = page.locator('.chip').nth(2)
  await expect(added).toHaveText('t1', { timeout: JOBS_TIMEOUT_MS })
  const check = page.getByTitle('The alignment of t1 is not accepted yet', { exact: true })
  await expect(check).toBeVisible()

  await page.keyboard.press('3')
  await expect(added).toHaveAttribute('aria-pressed', 'true')
  await page.keyboard.press('1')
  await page.keyboard.press('Shift+3')
  await expect(added).toHaveClass(/overlay/)

  await added.click({ button: 'right' })
  await page.locator('.menu-scan').getByRole('button', { name: 'Check alignment' }).click()
  await page.getByRole('button', { name: 'Accept', exact: true }).click()
  await expect(check).toHaveCount(0)

  await added.click({ button: 'right' })
  await page.getByRole('button', { name: 'Remove' }).click()
  await expect(page.locator('.chip:not(.add-scan)')).toHaveText(['T1', 'CT'])
  await expect(page.locator('.error-bar')).toHaveCount(0)
})

test('in review, digits and A, C, S change the slice and review stays on', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await page.keyboard.press('r')
  await expect(page.locator('.along-view.review')).toHaveCount(1)
  await expect(page.locator('.slice-view')).toBeVisible()

  await page.keyboard.press('1')
  await page.keyboard.press('c')

  await expect(page.locator('.view-warning')).toBeVisible()
  await expect(page.getByTitle('Coronal')).toHaveAttribute('aria-pressed', 'true')
  await expect(page.locator('.along-view.review')).toHaveCount(1)
})
