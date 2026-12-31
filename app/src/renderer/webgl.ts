/** What draws the views on this computer, or null when nothing can. */
export function webglRenderer(): string | null {
  const gl = document.createElement('canvas').getContext('webgl2')
  if (!gl) return null
  const names = gl.getExtension('WEBGL_debug_renderer_info')
  const renderer = gl.getParameter(names ? names.UNMASKED_RENDERER_WEBGL : gl.RENDERER) as string
  gl.getExtension('WEBGL_lose_context')?.loseContext()
  return renderer
}
