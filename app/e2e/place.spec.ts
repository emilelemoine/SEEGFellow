import { expect, type Page } from '@playwright/test'
import { test } from './app'

const JOBS_TIMEOUT_MS = 40_000
/** In the axial slice of the four-part view, inside the head, as shares of the view. */
const IN_AXIAL: [number, number][] = [
  [0.25, 0.22],
  [0.25, 0.28],
]

async function clickView(page: Page, [x, y]: [number, number]): Promise<void> {
  const box = (await page.locator('.slice-view').boundingBox())!
  await page.mouse.click(box.x + x * box.width, box.y + y * box.height)
}

test('an electrode is realigned from review, keeps its name, and undo takes it back', async ({
  page,
}) => {
  const rows = page.locator('.row')
  await expect(rows).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await rows.first().click()
  await page.keyboard.press('Enter')
  await page.keyboard.type('LA')
  await page.keyboard.press('Enter')
  await expect(rows.first()).toContainText('LA')
  const contacts = page.locator('.contacts tr')
  await expect(contacts).toHaveCount(6)

  await page.keyboard.press('r')
  await page.getByRole('button', { name: 'Realign', exact: true }).click()
  const panel = page.getByRole('region', { name: 'Realigning LA' })
  await expect(panel.getByRole('button', { name: 'Deepest' })).toHaveAttribute('aria-pressed', 'true')
  await expect(page.locator('.overview')).toBeVisible()
  await expect(page.getByText('Drawing the head...')).toHaveCount(0)
  await page.screenshot({ path: test.info().outputPath('realign.png') })

  // The ends it has now measure the same electrode.
  await page.keyboard.press('Enter')
  await expect(panel).toHaveCount(0)
  await expect(page.locator('.along-view.review')).toBeVisible()
  await expect(contacts).toHaveCount(6)

  await page.keyboard.press('p')
  await clickView(page, IN_AXIAL[0])
  await page.keyboard.press('p')
  await expect(panel.getByRole('button', { name: 'Outermost' })).toHaveAttribute('aria-pressed', 'true')
  await clickView(page, IN_AXIAL[1])
  await page.screenshot({ path: test.info().outputPath('moved.png') })
  await panel.getByRole('button', { name: 'Measure again' }).click()
  await expect(page.getByRole('button', { name: 'Space evenly' })).toBeVisible()
  await expect(rows.first()).toContainText('LA')

  await page.keyboard.press('ControlOrMeta+z')
  await expect(contacts).toHaveCount(6)
  await page.keyboard.press('p')
  await page.keyboard.press('Escape')
  await expect(page.locator('.along-view.review')).toBeVisible()
})

test('an electrode the CT does not show is added in review and spaced evenly', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await page.keyboard.press('r')
  await page.keyboard.press('n')
  await expect(page.getByRole('region', { name: 'Adding an electrode' })).toBeVisible()
  await clickView(page, IN_AXIAL[0])
  await clickView(page, IN_AXIAL[1])

  await expect(page.locator('.row')).toHaveCount(5)
  await expect(page.locator('.along-view.review')).toBeVisible()
  await page.locator('.even-spacing').getByLabel('Contacts').fill('8')
  await page.keyboard.press('Enter')

  await expect(page.locator('.contacts td:last-child')).toHaveText(Array(8).fill('e'))
  await expect(page.locator('.even-spacing')).toHaveCount(0)
  await expect(page.locator('[data-contact="8"]')).toHaveCount(2)
  await page.screenshot({ path: test.info().outputPath('even.png') })
})

test('a planned electrode that was not found is added under its name', async ({
  page,
  app,
  demo,
}) => {
  const rows = page.locator('.row')
  await expect(rows).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await app.evaluate(({ dialog }, file) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [file] })
  }, `${demo}.ros`)
  await page.getByRole('button', { name: 'Names from robot plan...' }).click()
  await expect(rows.first()).toContainText("J'")
  await rows.first().click()
  await page.keyboard.press('Delete')
  await expect(rows).toHaveCount(3)
  await page.screenshot({ path: test.info().outputPath('missing.png') })

  await page.keyboard.press('g')
  await page.locator('.missing').getByRole('button', { name: "J'", exact: true }).click()
  await expect(page.getByRole('region', { name: "Adding J'" })).toBeVisible()
  await clickView(page, IN_AXIAL[0])
  await clickView(page, IN_AXIAL[1])

  await expect(rows).toHaveCount(4)
  await expect(page.locator('.row.selected')).toContainText("J'")
  await expect(page.locator('.missing')).toHaveCount(0)
})
