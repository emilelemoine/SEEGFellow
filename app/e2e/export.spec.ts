import { type ElectronApplication, expect, type Page } from '@playwright/test'
import { join } from 'node:path'
import { IS_HIDDEN, test } from './app'

const JOBS_TIMEOUT_MS = 40_000

/** Exports the open case, and opens the file in a window that has nothing of the app. */
async function openExport(app: ElectronApplication, page: Page, file: string): Promise<Page> {
  await app.evaluate(({ dialog }, filePath) => {
    dialog.showSaveDialog = async () => ({ canceled: false, filePath })
  }, file)
  await page.locator('.case-name').click()
  await page.getByRole('button', { name: 'Export viewer...' }).click()
  await expect(page.getByText('Saved case.html')).toBeVisible({ timeout: JOBS_TIMEOUT_MS })

  const opened = app.waitForEvent('window')
  await app.evaluate(
    ({ BrowserWindow }, { path, isHidden }) => {
      const webPreferences = { backgroundThrottling: !isHidden }
      const window = new BrowserWindow({ width: 1400, height: 900, show: !isHidden, webPreferences })
      void window.loadFile(path)
    },
    { path: file, isHidden: IS_HIDDEN },
  )
  return opened
}

/** How many pixels of a view are neither black nor coloured: the scan, or the head. */
async function greyPixels(page: Page, view: string): Promise<number> {
  const picture = (await page.locator(view).first().screenshot()).toString('base64')
  return page.evaluate(async (base64) => {
    const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0))
    const image = await createImageBitmap(new Blob([bytes], { type: 'image/png' }))
    const context = new OffscreenCanvas(image.width, image.height).getContext('2d')!
    context.drawImage(image, 0, 0)
    const { data } = context.getImageData(0, 0, image.width, image.height)
    let count = 0
    for (let at = 0; at < data.length; at += 4) {
      const [r, g, b] = data.subarray(at, at + 3)
      if (r > 40 && Math.max(r, g, b) - Math.min(r, g, b) < 12) count += 1
    }
    return count
  }, picture)
}

test('an exported case opens from its file alone, without its CT, and cannot be changed', async ({
  page,
  app,
  demo,
}) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await page.locator('.row-name').first().dblclick()
  await page.keyboard.type('LA')
  await page.keyboard.press('Enter')
  await page.locator('.location-field').first().fill('Amygdala')
  await page.keyboard.press('Enter')
  await page.getByRole('button', { name: 'Align', exact: true }).click()
  await page.getByRole('button', { name: 'Run automatic' }).click()
  await expect(page.locator('.job-status progress')).toHaveCount(1)
  await expect(page.locator('.job-status progress')).toHaveCount(0, { timeout: JOBS_TIMEOUT_MS })
  await page.getByRole('button', { name: 'Accept', exact: true }).click()

  const viewer = await openExport(app, page, join(demo, '..', 'case.html'))
  const problems: string[] = []
  viewer.on('pageerror', ({ message }) => problems.push(message))
  viewer.on('request', (request) => {
    if (/^(https?|case):/.test(request.url())) problems.push(request.url())
  })

  await expect(viewer.locator('.chip')).toHaveText(['T1'])
  await expect(viewer.locator('.row')).toHaveCount(4)
  await expect(viewer.locator('.contacts tr').first()).toHaveText('1Amygdala')
  await expect(viewer.getByText('Loading T1...')).toHaveCount(0)
  await expect(viewer.getByText('Drawing the head...')).toHaveCount(0)
  await expect.poll(() => greyPixels(viewer, '.slice-view')).toBeGreaterThan(20_000)
  await expect.poll(() => greyPixels(viewer, '.overview')).toBeGreaterThan(5_000)

  const position = viewer.locator('.position')
  const first = (await position.textContent())!
  await viewer.keyboard.press('ArrowRight')
  await expect(position).not.toHaveText(first)
  await viewer.keyboard.press('ArrowLeft')
  await expect(position).toHaveText(first)
  await viewer.getByRole('button', { name: 'Coronal' }).click()
  await viewer.mouse.move(800, 450)
  await viewer.mouse.wheel(0, 80)
  await expect(position).not.toHaveText(first)

  await viewer.keyboard.press('Delete')
  await expect(viewer.locator('.row')).toHaveCount(4)
  await expect(viewer.locator('input[type="text"], .add-electrode, .tick')).toHaveCount(0)
  await expect(viewer.locator('.error-bar')).toHaveCount(0)
  expect(problems).toEqual([])
})
