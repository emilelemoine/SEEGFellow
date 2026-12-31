import { expect } from '@playwright/test'
import { copyFileSync, cpSync, existsSync, mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { test } from './app'

test.use({ isFresh: true })

const JOBS_TIMEOUT_MS = 40_000
const NAMES = ["J'", "P'", 'J', 'P']

test('a patient folder fills in a new case and holds it, and the plan names its electrodes', async ({
  app,
  demo,
}) => {
  const patient = join(demo, '..', 'patient')
  mkdirSync(patient)
  cpSync(join(demo, 'scans', 't1.nii.gz'), join(patient, 'rT1.nii.gz'))
  cpSync(join(demo, 'scans', 'ct.nii.gz'), join(patient, 'CT.nii.gz'))
  copyFileSync(`${demo}.ros`, join(patient, 'plan.ros'))
  const page = await app.firstWindow()
  const answerFolders = (folder: string) =>
    app.evaluate(({ ipcMain }, answer) => {
      ipcMain.removeHandler('pick-folder')
      ipcMain.handle('pick-folder', () => answer)
    }, folder)

  await page.getByRole('button', { name: 'New case' }).click()
  const saveIn = page.locator('.sheet-row', { hasText: 'Save in' }).locator('.chosen-path')
  const elsewhere = join(demo, '..')
  await answerFolders(elsewhere)
  await page.getByRole('button', { name: 'Folder...', exact: true }).click()
  await expect(saveIn).toHaveText(elsewhere)
  await answerFolders(patient)
  await page.getByRole('button', { name: 'Patient folder...' }).click()
  await expect(saveIn).toHaveText(patient)
  const row = (field: string) => page.locator(`[data-field="${field}"]`)
  await expect(row('t1')).toContainText('rT1.nii.gz')
  await expect(row('ct')).toContainText('CT.nii.gz')
  await expect(row('ros')).toContainText('plan.ros')
  await page.getByLabel('Case name').fill('made')
  await expect(saveIn).toHaveText(`${patient}/made`)
  await page.screenshot({ path: test.info().outputPath('new-case.png') })
  await page.getByRole('button', { name: 'Create' }).click()

  await expect(page.locator('.row-name')).toHaveText(NAMES, { timeout: JOBS_TIMEOUT_MS })
  expect(existsSync(join(patient, 'made', 'case.json'))).toBe(true)
})

test('a plan names the electrodes of an open case, and undo takes it back', async ({
  page,
  app,
  demo,
}) => {
  const names = page.locator('.row-name')
  await expect(names).toHaveCount(4, { timeout: JOBS_TIMEOUT_MS })
  await names.first().dblclick()
  await page.keyboard.type('LA')
  await page.keyboard.press('Enter')
  await expect(names.first()).toHaveText('LA')
  await app.evaluate(({ dialog }, file) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [file] })
  }, `${demo}.ros`)

  await page.getByRole('button', { name: 'Names from robot plan...' }).click()

  await expect(names).toHaveText(['LA', ...NAMES.slice(1)])
  await expect(page.locator('.row').first()).toContainText("plan: J'")
  await expect(page.getByText('Planned, not found')).toHaveCount(0)
  await page.screenshot({ path: test.info().outputPath('list.png') })
  await page.locator('.row').nth(1).click()
  await page.keyboard.press('ControlOrMeta+z')
  await expect(names).toHaveText(['LA', 'unnamed', 'unnamed', 'unnamed'])
})
