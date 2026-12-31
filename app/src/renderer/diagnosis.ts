import { version } from '../../package.json'
import type { Diagnosis, EngineError, Ping } from '../shared/protocol'
import { webglRenderer } from './webgl'

export interface Finding {
  label: string
  value: string
}

const yesOrNo = (is: boolean): string => (is ? 'yes' : 'no')

/** For pasting into a message. */
export function asText(findings: Finding[]): string {
  return findings.map(({ label, value }) => `${label}: ${value}`).join('\n')
}

/** What this computer gives the app. Like the engine's, it names no patient and no file. */
export async function appFindings(): Promise<Finding[]> {
  const { os, totalMemoryGb, cpus } = await window.seeg.systemInfo()
  const renderer = webglRenderer()
  return [
    { label: 'App version', value: version },
    { label: 'Build', value: __BUILD__ },
    { label: 'System', value: os },
    { label: 'Memory', value: `${totalMemoryGb} GB` },
    { label: 'Processors', value: String(cpus) },
    { label: 'WebGL2', value: renderer ? `available, ${renderer}` : 'missing' },
  ]
}

export async function engineFindings(): Promise<Finding[]> {
  try {
    const ping = await window.seeg.request<Ping>('ping')
    const found = await window.seeg.request<Diagnosis>('diagnose')
    return [
      { label: 'Engine version', value: `${ping.engine_version}, protocol ${ping.protocol}` },
      { label: 'Engine system', value: `${found.platform}, Python ${found.python}` },
      ...Object.entries(found.packages).map(([label, value]) => ({ label, value })),
      { label: 'Brain region models found', value: yesOrNo(found.models_found) },
      { label: 'Temporary folder writable', value: yesOrNo(found.temp_writable) },
    ]
  } catch (error) {
    return [{ label: 'Engine', value: (error as EngineError).message }]
  }
}
