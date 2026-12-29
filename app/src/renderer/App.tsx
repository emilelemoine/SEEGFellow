import { AlongView } from './AlongView'
import { ElectrodeDetail } from './ElectrodeDetail'
import { ElectrodeList } from './ElectrodeList'
import { ErrorBar } from './ErrorBar'
import { KeyHelp } from './KeyHelp'
import { NewCase } from './NewCase'
import { SliceView } from './SliceView'
import { StatusBar } from './StatusBar'
import { useStore } from './store'
import { TopBar } from './TopBar'
import { Welcome } from './Welcome'

export function App() {
  const folder = useStore((s) => s.case?.folder)
  const sheet = useStore((s) => s.sheet)
  const isAlong = useStore((s) => s.view === 'along')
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
            <div className="views">
              <SliceView key={folder} />
              {isAlong && <AlongView />}
            </div>
          </>
        )}
      </main>
      <StatusBar />
      {sheet === 'new-case' && <NewCase />}
      {sheet === 'keys' && <KeyHelp />}
    </div>
  )
}
