import { expect } from '@playwright/test'
import { test } from './app'

const JOBS_TIMEOUT_MS = 40_000

test('the CT is aligned, moved by keys and accepted, and stays so', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await page.keyboard.press('1')
  await expect(page.locator('.view-warning')).toBeVisible()

  await page.locator('.chip', { hasText: 'CT' }).locator('.amber-dot').click()
  await page.getByRole('button', { name: 'Run automatic' }).click()
  await expect(page.getByRole('button', { name: 'Run automatic again' })).toBeEnabled({
    timeout: JOBS_TIMEOUT_MS,
  })
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('q')
  await page.keyboard.press('Enter')
  await expect(page.locator('.align-panel')).toHaveCount(0)
  await expect(page.locator('.amber-dot')).toHaveCount(0)

  await page.locator('.case-name').click()
  await page.getByRole('button', { name: 'Close case' }).click()
  await page.getByRole('button', { name: 'Open case' }).click()
  await expect(page.locator('.chip:not(.add-scan)')).toHaveText(['T1', 'CT'])
  await expect(page.locator('.amber-dot')).toHaveCount(0)
  await page.keyboard.press('1')
  await expect(page.locator('.view-warning')).toHaveCount(0)
})

test('a CT that is right from the start can be accepted as it is', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await page.locator('.chip', { hasText: 'CT' }).locator('.amber-dot').click()
  await page.keyboard.press('Enter')

  await expect(page.locator('.align-panel')).toHaveCount(0)
  await expect(page.locator('.view-warning')).toHaveCount(0)
})
