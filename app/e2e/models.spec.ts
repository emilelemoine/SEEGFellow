import { _electron, expect, type ElectronApplication } from '@playwright/test'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { PACKED_APP, test } from './app'

const APP = resolve(import.meta.dirname, '..')
const FOUND = 'Brain region models found'
const MODEL_FILES = [
  'unet.onnx',
  'l2l.onnx',
  'unet2.onnx',
  'unet2_head.onnx',
  'unet_parc.onnx',
  'unet_parc_head.onnx',
  'labels.json',
]

/** The app without the models that the source folder may hold. */
function launch(userData: string): Promise<ElectronApplication> {
  return _electron.launch({
    executablePath: PACKED_APP,
    args: [...(PACKED_APP ? [] : [APP]), `--user-data-dir=${userData}`],
    env: {
      ...process.env,
      SEEGFELLOW_ENGINE_CMD: 'uv run --frozen python -m seegfellow',
    } as Record<string, string>,
  })
}

async function diagnostics(app: ElectronApplication) {
  const page = await app.firstWindow()
  await page.getByRole('button', { name: 'Diagnostics' }).click()
  return { page, found: page.locator(`dt:text-is("${FOUND}") + dd`) }
}

function answerFolderDialog(app: ElectronApplication, folder: string): Promise<void> {
  return app.evaluate(({ dialog }, picked) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [picked] })
  }, folder)
}

test('the models folder is chosen once and found again at the next start, with a newer app beside it', async ({}, testInfo) => {
  const models = testInfo.outputPath('models')
  const userData = testInfo.outputPath('user-data')
  mkdirSync(join(models, 'synthseg'), { recursive: true })
  for (const name of MODEL_FILES) writeFileSync(join(models, 'synthseg', name), '')

  const first = await launch(userData)
  const { page, found } = await diagnostics(first)
  await expect(found).toHaveText('no')
  const choose = page.getByRole('button', { name: 'Choose models folder...' })
  await answerFolderDialog(first, testInfo.outputPath())
  await choose.click()
  await expect(page.getByRole('alert')).toContainText('does not hold the brain region models')
  await answerFolderDialog(first, models)
  await choose.click()
  await expect(found).toHaveText('yes')
  await expect(page.getByRole('alert')).toHaveCount(0)
  await first.close()

  const current = testInfo.outputPath('Current version')
  mkdirSync(current)
  for (const system of ['win', 'arm64-mac']) {
    writeFileSync(join(current, `SEEGFellow-99.0.0-${system}.zip`), '')
  }
  const second = await launch(userData)
  await expect((await second.firstWindow()).getByRole('status')).toContainText('Version 99.0.0')
  await expect((await diagnostics(second)).found).toHaveText('yes')
  await second.close()
})

test('a case that lacks models offers to choose their folder', async ({ demo }) => {
  const app = await launch(join(demo, '..', 'user-data'))
  const page = await app.firstWindow()
  await answerFolderDialog(app, demo)
  await page.getByRole('button', { name: 'Open case' }).click()
  await page.getByRole('button', { name: 'Regions' }).click()
  await page.getByRole('button', { name: 'Run SynthSeg' }).click()
  const bar = page.locator('.error-bar')
  await expect(bar).toContainText('were not found')
  await bar.getByRole('button', { name: 'Choose models folder...' }).click()
  await expect(bar).toContainText('does not hold the brain region models')
  await app.close()
})
