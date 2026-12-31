import { Diagnostics } from './Diagnostics'
import { ElectrodeDetail } from './ElectrodeDetail'
import { ElectrodeList } from './ElectrodeList'
import { ErrorBar } from './ErrorBar'
import { KeyHelp } from './KeyHelp'
import { KEYS, MOUSE } from './keys'
import { NewCase } from './NewCase'
import { StatusBar } from './StatusBar'
import { useStore } from './store'
import { TopBar } from './TopBar'
import { Views } from './Views'
import { Welcome } from './Welcome'

export function App() {
  const folder = useStore((s) => s.case?.folder)
  const sheet = useStore((s) => s.sheet)
  return (
    <div className="app">
      {folder && <TopBar />}
      <ErrorBar />
      <main className="main">
        {!folder && <Welcome />}
        {folder && (
          <>
            <aside className="side">
              <ElectrodeList />
              <ElectrodeDetail />
            </aside>
            <Views key={folder} />
          </>
        )}
      </main>
      <StatusBar />
      {sheet === 'new-case' && <NewCase />}
      {sheet === 'keys' && <KeyHelp rows={[...KEYS, ...MOUSE]} />}
      {sheet === 'diagnostics' && <Diagnostics />}
    </div>
  )
}
