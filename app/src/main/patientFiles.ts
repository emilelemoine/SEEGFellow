/** Finds the scans and the robot's plan of one patient by the names of files and folders. */

import type { Dirent } from 'node:fs'
import { readdir } from 'node:fs/promises'
import { join } from 'node:path'
import type { PatientFiles } from '../shared/protocol'

const NIFTI_ENDINGS = ['.nii', '.nii.gz']
const PLAN_ENDING = '.ros'
/** Marks a scan resampled onto another. The original is sharper, so it goes first. */
const RESAMPLED_PREFIX = 'r'

export async function findPatientFiles(folder: string): Promise<PatientFiles> {
  const entries = (await readdir(folder, { withFileTypes: true })).filter(
    ({ name }) => !name.startsWith('.'), // a Mac leaves "._plan.ros" beside "plan.ros"
  )
  const pathOf = (entry: Dirent | undefined) => (entry ? join(folder, entry.name) : null)
  const plans = entries.filter(
    (entry) => !entry.isDirectory() && entry.name.toLowerCase().endsWith(PLAN_ENDING),
  )
  return {
    t1: pathOf(findScan(entries, 't1')),
    ct: pathOf(findScan(entries, 'ct')),
    ros: pathOf(plans.length === 1 ? plans[0] : undefined),
  }
}

/** A DICOM folder or a NIfTI file called `name`, in any case, or `name` with an "r" before it. */
function findScan(entries: Dirent[], name: string): Dirent | undefined {
  const isCalled = (entry: Dirent, wanted: string) => {
    const actual = entry.name.toLowerCase()
    if (entry.isDirectory()) return actual === wanted
    return NIFTI_ENDINGS.some((ending) => actual === wanted + ending)
  }
  for (const wanted of [name, RESAMPLED_PREFIX + name]) {
    const matches = entries.filter((entry) => isCalled(entry, wanted))
    const found = matches.find((entry) => entry.isDirectory()) ?? matches[0]
    if (found) return found
  }
  return undefined
}
