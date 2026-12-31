import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, expect, test } from 'vitest'
import { findUpdate } from '../src/main/update'

let drive: string
beforeEach(() => {
  drive = mkdtempSync(join(tmpdir(), 'drive-'))
  mkdirSync(join(drive, 'Current version'))
})
afterEach(() => rmSync(drive, { recursive: true }))

async function newest(files: string[], models = 'SEEGFellow-models') {
  for (const name of files) writeFileSync(join(drive, 'Current version', name), '')
  return (await findUpdate(join(drive, models), '0.9.0', 'win32'))?.version ?? null
}

test('the newest zip is offered, by its numbers and not its letters', async () => {
  expect(await newest(['SEEGFellow-0.9.1-win.zip', 'SEEGFellow-0.10.0-win.zip'])).toBe('0.10.0')
})

test('the same version, an older one, the Mac one and other files are not offered', async () => {
  const files = ['SEEGFellow-0.9.0-win.zip', 'SEEGFellow-0.8.9-win.zip']
  expect(await newest([...files, 'SEEGFellow-1.0.0-arm64-mac.zip', 'notes.txt'])).toBeNull()
})

test('models that were extracted one folder deeper do not hide the update', async () => {
  const deeper = join('SEEGFellow-models', 'SEEGFellow-models')
  expect(await newest(['SEEGFellow-1.0.0-win.zip'], deeper)).toBe('1.0.0')
})

test('a drive that is away gives no update and no error', async () => {
  expect(await findUpdate(join(drive, 'gone', 'far', 'models'), '0.9.0', 'win32')).toBeNull()
})
