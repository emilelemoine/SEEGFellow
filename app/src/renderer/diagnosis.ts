import { version } from '../../package.json'
import type { Diagnosis, EngineError, Ping } from '../shared/protocol'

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
  return [
    { label: 'App version', value: version },
    { label: 'System', value: os },
    { label: 'Memory', value: `${totalMemoryGb} GB` },
    { label: 'Processors', value: String(cpus) },
    { label: 'WebGL2', value: webgl2() },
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

function webgl2(): string {
  const gl = document.createElement('canvas').getContext('webgl2')
  if (!gl) return 'missing'
  const names = gl.getExtension('WEBGL_debug_renderer_info')
  const renderer = gl.getParameter(names ? names.UNMASKED_RENDERER_WEBGL : gl.RENDERER) as string
  gl.getExtension('WEBGL_lose_context')?.loseContext()
  return `available, ${renderer}`
}
