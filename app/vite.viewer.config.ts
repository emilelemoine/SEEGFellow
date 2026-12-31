/** Builds the page of an exported case: one HTML file that needs no other. */

import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

const PAGE = 'index.html'
/** In a script element, this would hide the element's end from the browser. */
const COMMENT_START = '<!--'

/** Puts the script and the styles in the page itself. */
function inline(): Plugin {
  return {
    name: 'inline',
    enforce: 'post',
    generateBundle(_, bundle) {
      const page = bundle[PAGE]
      if (page?.type !== 'asset') throw new Error('The viewer has no page.')
      let html = String(page.source)
      for (const [file, output] of Object.entries(bundle)) {
        if (file === PAGE) continue
        const tag = new RegExp(`<(script|link)[^>]*(src|href)="[^"]*${file}"[^>]*>(</script>)?`)
        if (!tag.test(html)) throw new Error(`The viewer's page cannot hold ${file}.`)
        // A function, because "$" has a meaning in a replacement text.
        html = html.replace(tag, () =>
          output.type === 'chunk' ? asScript(output.code) : `<style>${output.source}</style>`,
        )
        delete bundle[file]
      }
      page.source = html
    },
  }
}

function asScript(code: string): string {
  if (code.includes(COMMENT_START)) throw new Error(`The viewer's script holds ${COMMENT_START}.`)
  return `<script type="module">${code.replaceAll('</script', '<\\/script')}</script>`
}

export default defineConfig({
  root: 'src/viewer',
  plugins: [react(), inline()],
  build: {
    outDir: '../../out/viewer',
    emptyOutDir: true,
    assetsInlineLimit: Number.MAX_SAFE_INTEGER,
    chunkSizeWarningLimit: Number.MAX_SAFE_INTEGER,
    modulePreload: false,
    rollupOptions: { output: { codeSplitting: false } },
  },
})
