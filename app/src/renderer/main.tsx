import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import type { Ping, SeegApi } from '../shared/protocol'

declare global {
  interface Window {
    seeg: SeegApi
  }
}

function App() {
  const [version, setVersion] = useState('')
  useEffect(() => {
    void window.seeg.request<Ping>('ping').then((ping) => setVersion(ping.engine_version))
  }, [])
  return <p>Engine {version}</p>
}

createRoot(document.getElementById('root')!).render(<App />)
