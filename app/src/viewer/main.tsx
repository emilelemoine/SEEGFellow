import { createRoot } from 'react-dom/client'
import { readCaseFilesWith } from '../renderer/caseFiles'
import { selectElectrode, setState } from '../renderer/store'
import { webglRenderer } from '../renderer/webgl'
import '../renderer/styles.css'
import { handleKey } from './keys'
import { exportedCase, readEmbedded } from './pageData'
import { Viewer } from './Viewer'
import './viewer.css'

const NO_WEBGL =
  'This browser cannot draw the scans: WebGL2 is missing. Try Edge or Chrome, or another computer.'

function start(root: HTMLElement): void {
  if (!webglRenderer()) {
    root.querySelector('.page-note')!.textContent = NO_WEBGL
    return
  }
  const { exported, head, ...shown } = exportedCase()
  document.title = `${shown.name} - SEEG viewer`
  readCaseFilesWith(readEmbedded)
  setState({
    case: {
      ...shown,
      folder: '',
      schema: 0,
      segmentation: null,
      plan: [],
      next_electrode: 0,
      next_scan: 0,
      proposed: true,
    },
    exported: { on: exported, head },
    shownScan: shown.scans[0].id,
    view: 'four',
  })
  const [first] = shown.electrodes
  if (first) selectElectrode(first.id)
  window.addEventListener('keydown', handleKey, { capture: true })
  createRoot(root).render(<Viewer />)
}

start(document.getElementById('root')!)
