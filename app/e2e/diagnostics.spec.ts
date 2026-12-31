import { expect } from '@playwright/test'
import { test } from './app'

test('Diagnostics, from the gear, copies what it found without naming the case', async ({ page, demo }) => {
  // Keeps the clipboard of whoever runs the tests.
  await page.evaluate(() => {
    navigator.clipboard.writeText = async (text) => void (document.body.dataset.copied = text)
  })
  await page.getByRole('button', { name: 'Settings' }).click()
  await page.getByRole('button', { name: 'Diagnostics' }).click()
  await expect(page.getByText('Engine version')).toBeVisible()
  await page.getByRole('button', { name: 'Copy' }).click()
  await expect(page.getByRole('button', { name: 'Copied' })).toBeVisible()

  const text = await page.evaluate(() => document.body.dataset.copied)
  expect(text).toMatch(/^Build: \d{4}-\d\d-\d\d · [0-9a-f]{7,}/m)
  expect(text).toMatch(/^WebGL2: available, ./m)
  expect(text).toMatch(/^Engine version: \d/m)
  expect(text).toMatch(/^onnxruntime: \d/m)
  expect(text).toMatch(/^Temporary folder writable: yes$/m)
  expect(text).not.toContain(demo)
})
