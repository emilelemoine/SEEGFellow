import { expect, type Page } from '@playwright/test'
import { test } from './app'

const JOBS_TIMEOUT_MS = 40_000

const alignButton = (page: Page) => page.getByRole('button', { name: 'Align', exact: true })

test('the T1 is aligned, moved by keys and accepted, and stays so', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await page.keyboard.press('1')
  await expect(page.locator('.view-warning')).toBeVisible()

  await alignButton(page).click()
  await page.getByRole('button', { name: 'Run automatic' }).click()
  await expect(page.getByRole('button', { name: 'Run automatic again' })).toBeEnabled({
    timeout: JOBS_TIMEOUT_MS,
  })
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('q')
  await page.keyboard.press('Enter')
  await expect(page.locator('.align-panel')).toHaveCount(0)
  await expect(alignButton(page)).not.toHaveClass(/todo/)

  await page.locator('.case-name').click()
  await page.getByRole('button', { name: 'Close case' }).click()
  await page.getByRole('button', { name: 'Open case' }).click()
  await expect(page.locator('.chip:not(.add-scan)')).toHaveText(['T1', 'CT'])
  await expect(alignButton(page)).not.toHaveClass(/todo/)
  await page.keyboard.press('1')
  await expect(page.locator('.view-warning')).toHaveCount(0)
})

test('a T1 that is right from the start can be accepted as it is', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await page.keyboard.press('1')
  await page.getByRole('button', { name: 'Align T1' }).click()
  await page.keyboard.press('Enter')

  await expect(page.locator('.align-panel')).toHaveCount(0)
  await expect(page.locator('.view-warning')).toHaveCount(0)
})

test('the CT is laid over the T1 by one button, and taken off again', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  const overlay = page.getByRole('button', { name: 'Overlay' })
  await overlay.click()
  await expect(page.locator('.chip', { hasText: 'T1' })).toHaveAttribute('aria-pressed', 'true')
  await expect(page.locator('.chip', { hasText: 'CT' })).toHaveClass(/overlay/)

  await page.getByLabel('Overlay opacity').fill('0.8')
  await overlay.click()
  await expect(page.locator('.chip.overlay')).toHaveCount(0)
  await expect(page.getByLabel('Overlay opacity')).toHaveCount(0)
})
