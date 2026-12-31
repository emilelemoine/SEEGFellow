import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, beforeEach, expect, test } from 'vitest'
import { findPatientFiles } from '../src/main/patientFiles'

let folder: string
beforeEach(() => {
  folder = mkdtempSync(join(tmpdir(), 'patient-'))
})
afterEach(() => rmSync(folder, { recursive: true }))

async function found(folders: string[], files: string[]) {
  for (const name of folders) mkdirSync(join(folder, name))
  for (const name of files) writeFileSync(join(folder, name), '')
  const { t1, ct, ros } = await findPatientFiles(folder)
  return [t1, ct, ros].map((path) => path && basename(path))
}

test('resampled scans are taken when there is no original', async () => {
  expect(await found(['rT1', 'rCT', 'CT old'], ['Plan.ROS', '._Plan.ROS'])).toEqual([
    'rT1',
    'rCT',
    'Plan.ROS',
  ])
})

test('an original goes before a resampled scan, as a folder or as a file', async () => {
  expect(await found(['rT1', 'rCT', 'ct'], ['T1.nii.gz'])).toEqual(['T1.nii.gz', 'ct', null])
})

test('one of two plans is not chosen for the user', async () => {
  expect(await found([], ['a.ros', 'b.ros'])).toEqual([null, null, null])
})
