import { ErrorBar } from './ErrorBar'
import { NewCase } from './NewCase'
import { StatusBar } from './StatusBar'
import { useStore } from './store'
import { TopBar } from './TopBar'
import { Welcome } from './Welcome'

export function App() {
  const isOpen = useStore((s) => s.case !== null)
  const sheet = useStore((s) => s.sheet)
  return (
    <div className="app">
      {isOpen && <TopBar />}
      <ErrorBar />
      <main className="main">{!isOpen && <Welcome />}</main>
      <StatusBar />
      {sheet === 'new-case' && <NewCase />}
    </div>
  )
}
