import { expect } from '@playwright/test'
import { test } from './app'

test.use({ isFresh: true })

/** The first start of the packed app is slow on GitHub's Windows computers. */
const FIRST_START_MS = 30_000

test('an opened case shows its two scans and a canvas', async ({ page }) => {
  await expect(page.locator('.chip:not(.add-scan)')).toHaveText(['T1', 'CT'], {
    timeout: FIRST_START_MS,
  })
  await expect(page.locator('.slice-view canvas').first()).toBeVisible()
  await expect(page.getByText('Loading CT...')).toHaveCount(0)
  await expect(page.locator('.error-bar')).toHaveCount(0)
})

test('Shift+drag moves the image and leaves the crosshair where it is in the scan', async ({
  page,
}) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: 40_000 })
  await page.locator('.row').first().click()
  const position = page.locator('.position')
  const place = (await position.textContent())!
  const crosshairX = () =>
    page.locator('.slice-view .marks').evaluate((canvas: HTMLCanvasElement) => {
      const { width } = canvas
      const top = canvas.getContext('2d')!.getImageData(0, 2, width, 1).data
      return Array.from({ length: width }, (_, x) => x).find((x) => top[4 * x + 3] > 100)! / devicePixelRatio
    })
  const before = await crosshairX()

  const box = (await page.locator('.slice-view').boundingBox())!
  const [x, y] = [box.x + box.width / 3, box.y + box.height / 3]
  await page.keyboard.down('Shift')
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + 80, y, { steps: 4 })
  await page.mouse.up()
  await page.keyboard.up('Shift')

  await expect.poll(async () => Math.round((await crosshairX()) - before)).toBe(80)
  await expect(position).toHaveText(place)
})

test('a job cancelled as soon as it starts ends, and the case closes', async ({ page }) => {
  await expect(page.locator('.row')).toHaveCount(4, { timeout: 40_000 })
  await page.getByRole('button', { name: 'Settings' }).click()
  await page.getByRole('button', { name: 'Find electrodes' }).click()
  await page.getByRole('button', { name: 'Cancel' }).click()
  await expect(page.locator('.job-status progress')).toHaveCount(0)

  await page.locator('.case-name').click()
  await page.getByRole('button', { name: 'Close case' }).click()
  await expect(page.getByRole('button', { name: 'New case' })).toBeVisible()
})
