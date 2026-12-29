import { createRoot } from 'react-dom/client'
import { App } from './App'
import { handleKey } from './keys'
import { handleEvent } from './store'
import './styles.css'

window.seeg.onEvent(handleEvent)
window.addEventListener('keydown', handleKey, { capture: true })
createRoot(document.getElementById('root')!).render(<App />)
