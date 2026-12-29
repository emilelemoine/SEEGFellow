import { expect, type Page } from '@playwright/test'
import { test } from './app'

const JOBS_TIMEOUT_MS = 40_000
/** Of the brain's width. Left in the T1's own space, the brain is off by several times this. */
const MAX_OFFSET = 0.07

/** How far the middle of all electrodes is from that of the brain, as a share of its width. */
async function electrodesOffset(page: Page): Promise<number> {
  const picture = (await page.locator('.overview').screenshot()).toString('base64')
  return page.evaluate(async (base64) => {
    const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0))
    const image = await createImageBitmap(new Blob([bytes], { type: 'image/png' }))
    const context = new OffscreenCanvas(image.width, image.height).getContext('2d')!
    context.drawImage(image, 0, 0)
    const { data } = context.getImageData(0, 0, image.width, image.height)
    const brain = { x: 0, y: 0, count: 0, left: Infinity, right: 0 }
    const marks = { x: 0, y: 0, count: 0 }
    for (let at = 0; at < data.length; at += 4) {
      const [r, g, b] = data.subarray(at, at + 3)
      const [x, y] = [(at / 4) % image.width, Math.floor(at / 4 / image.width)]
      const isColoured = Math.max(r, g, b) - Math.min(r, g, b) > 60
      if (!isColoured && r < 25) continue
      const part = isColoured ? marks : brain
      part.x += x
      part.y += y
      part.count += 1
      if (isColoured) continue
      brain.left = Math.min(brain.left, x)
      brain.right = Math.max(brain.right, x)
    }
    const across = marks.x / marks.count - brain.x / brain.count
    const down = marks.y / marks.count - brain.y / brain.count
    return Math.hypot(across, down) / (brain.right - brain.left)
  }, picture)
}

test('imported regions name the contacts and give a brain once the T1 is aligned', async ({ page, app, demo }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await app.evaluate(({ dialog }, file) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [file] })
  }, `${demo}-labels.nii.gz`)
  await page.locator('[data-electrode="e1"]').click()
  const region = page.locator('.location-field').first()
  await expect(region).toHaveAttribute('placeholder', 'Type a location')
  await page.keyboard.press('d')
  const hint = page.getByText('Brain surface appears when')
  await expect(hint).toBeVisible()

  const regions = page.getByRole('button', { name: 'Regions' })
  await expect(regions).toHaveClass(/todo/)
  await regions.click()
  await page.getByRole('button', { name: 'Import a segmentation file...' }).click()
  await expect(regions).not.toHaveClass(/todo/)
  await expect(page.getByText('Align the T1 to see regions.')).toBeVisible()
  await page.getByRole('button', { name: 'Align', exact: true }).click()
  await page.getByRole('button', { name: 'Run automatic' }).click()

  await expect(region).toHaveAttribute('placeholder', /^(left|right) cerebral/, { timeout: JOBS_TIMEOUT_MS })
  await expect(page.locator('.position')).toContainText((await region.getAttribute('placeholder'))!)

  await page.keyboard.press('d')
  await expect(page.locator('.overview')).toBeVisible()
  await expect(hint).toHaveCount(0)
  await expect.poll(() => electrodesOffset(page)).toBeLessThan(MAX_OFFSET)

  const regionOf4 = page.locator('.location-field').nth(3)
  await expect(regionOf4).toHaveAttribute('placeholder', 'right cerebral white matter')
  await page.keyboard.press('r')
  const [from, to] = [4, 5].map((n) => page.locator(`[data-contact="${n}"][data-axis="u"] .hit`))
  await from.first().dragTo(to.first(), { force: true })
  await expect(regionOf4).toHaveAttribute('placeholder', 'right cerebral cortex')
  await expect(page.locator('.error-bar')).toHaveCount(0)
})
