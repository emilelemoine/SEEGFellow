import { expect, type Page } from '@playwright/test'
import { test } from './app'

const PROPOSALS_TIMEOUT_MS = 40_000

const idsOf = (page: Page, side: 'Left' | 'Right') =>
  page
    .getByRole('region', { name: side, exact: true })
    .locator('.row')
    .evaluateAll((rows) => rows.map((row) => row.getAttribute('data-electrode')))

async function reopen(page: Page): Promise<void> {
  await page.locator('.case-name').click()
  await page.getByRole('button', { name: 'Close case' }).click()
  await page.getByRole('button', { name: 'Open case' }).click()
  await expect(page.locator('.row')).toHaveCount(4)
}

test('an electrode is dragged within its side and to the other, and undo takes it back', async ({
  page,
}) => {
  const row = (id: string) => page.locator(`[data-electrode="${id}"]`)
  const top = { targetPosition: { x: 60, y: 4 } }
  const bottom = { targetPosition: { x: 60, y: 24 } }
  await expect(page.locator('.row')).toHaveCount(4, { timeout: PROPOSALS_TIMEOUT_MS })
  expect(await idsOf(page, 'Left')).toEqual(['e4', 'e2'])
  expect(await idsOf(page, 'Right')).toEqual(['e1', 'e3'])

  await row('e4').dragTo(row('e2'), bottom)
  await expect.poll(() => idsOf(page, 'Left')).toEqual(['e2', 'e4'])
  await row('e3').dragTo(row('e4'), top)
  await expect.poll(() => idsOf(page, 'Left')).toEqual(['e2', 'e3', 'e4'])
  expect(await idsOf(page, 'Right')).toEqual(['e1'])
  await expect(page.locator('.drop-line')).toHaveCount(0)

  await reopen(page)
  expect(await idsOf(page, 'Left')).toEqual(['e2', 'e3', 'e4'])
  await row('e1').dragTo(row('e2'), top)
  await expect.poll(() => idsOf(page, 'Right')).toEqual([])
  await page.keyboard.press('ControlOrMeta+z')
  await expect.poll(() => idsOf(page, 'Right')).toEqual(['e1'])
})

test('an electrode let go right after it reaches its place is moved', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: PROPOSALS_TIMEOUT_MS })
  const transfer = await page.evaluateHandle(() => new DataTransfer())
  await page.locator('[data-electrode="e1"]').dispatchEvent('dragstart', { dataTransfer: transfer })
  await expect(page.locator('.row.dragged')).toHaveCount(1)

  // Both in one task, as when the app is busy and the mouse is not.
  await page.locator('[data-electrode="e2"]').evaluate((row) => {
    const at = { clientY: row.getBoundingClientRect().top + 1, bubbles: true, cancelable: true }
    row.dispatchEvent(new DragEvent('dragover', at))
    row.dispatchEvent(new DragEvent('drop', at))
  })

  await expect.poll(() => idsOf(page, 'Left')).toEqual(['e4', 'e1', 'e2'])
})

test('locations are typed one contact after the other while the views change', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: PROPOSALS_TIMEOUT_MS })
  await page.locator('.row').first().click()
  const field = (number: number) => page.getByLabel(`Location of contact ${number}`)

  await page.keyboard.press('t')
  await page.keyboard.type('amygdala')
  await page.keyboard.press('Enter')
  await expect(field(2)).toBeFocused()
  await page.keyboard.type('white')
  await page.getByTitle('Coronal').click()
  await page.locator('.chip', { hasText: 'T1' }).click()
  await expect(page.getByTitle('Coronal')).toHaveAttribute('aria-pressed', 'true')
  await page.keyboard.type(' matter')
  await page.keyboard.press('Enter')
  await page.keyboard.type('not kept')
  await page.keyboard.press('Escape')
  await page.keyboard.press('a')
  await expect(page.getByTitle('Axial')).toHaveAttribute('aria-pressed', 'true')

  await field(6).click()
  await expect(page.locator('.contacts tr').nth(5)).toHaveClass('selected')
  await page.keyboard.type('MTG')
  await page.keyboard.press('Enter')
  await expect(field(6)).not.toBeFocused()
  await expect(page.locator('.position')).toContainText('MTG')

  await reopen(page)
  await page.locator('.row').first().click()
  const typed = await page
    .locator('.location-field')
    .evaluateAll((fields) => fields.map((each) => (each as HTMLInputElement).value))
  expect(typed).toEqual(['amygdala', 'white matter', '', '', '', 'MTG'])
})

test('how an electrode was measured shows only on a right-click', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: PROPOSALS_TIMEOUT_MS })
  await page.locator('.row').first().click()
  const measurement = page.getByRole('region', { name: 'Measurement' })
  await expect(measurement).toBeHidden()

  await page.locator('.row').nth(1).click({ button: 'right' })
  await expect(page.locator('.row').nth(1)).toHaveClass(/selected/)
  await expect(measurement).toContainText('6 contacts (6 measured)')
  await measurement.getByLabel('Contacts').fill('8')
  await page.keyboard.press('Enter')
  await expect(measurement).toContainText('You typed 8, the CT shows 6.')
  await page.keyboard.press('Escape')
  await expect(measurement).toBeHidden()
})
