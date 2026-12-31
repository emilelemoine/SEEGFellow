/** Reads the case that the engine wrote into this page. */

import type { ExportedCase } from '../shared/protocol'

export function exportedCase(): ExportedCase {
  return JSON.parse(document.getElementById('case')!.textContent!) as ExportedCase
}

/** `file` is the path it had in the case folder. */
export async function readEmbedded(file: string): Promise<ArrayBuffer> {
  const holder = document.querySelector(`script[data-file="${CSS.escape(file)}"]`)
  if (!holder) throw new Error(`${file} is not in this page`)
  const response = await fetch(`data:application/octet-stream;base64,${holder.textContent}`)
  return response.arrayBuffer()
}
