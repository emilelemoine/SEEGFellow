import { createRoot } from 'react-dom/client'
import { App } from './App'
import { handleEvent } from './store'
import './styles.css'

window.seeg.onEvent(handleEvent)
createRoot(document.getElementById('root')!).render(<App />)
