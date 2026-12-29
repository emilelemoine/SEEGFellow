import { expect } from '@playwright/test'
import { test } from './app'

test('an opened case shows its two scans and a canvas', async ({ page }) => {
  await expect(page.locator('.chip:not(.add-scan)')).toHaveText(['T1', 'CT'])
  await expect(page.locator('.slice-view canvas').first()).toBeVisible()
  await expect(page.getByText('Loading CT...')).toHaveCount(0)
  await expect(page.locator('.error-bar')).toHaveCount(0)
})
