import { setState, useStore } from './store'

export function ErrorBar() {
  const error = useStore((s) => s.error)
  if (!error) return null
  const close = () => setState({ error: null })
  const { retry } = error
  return (
    <div className="error-bar" role="alert">
      <span className="error-message">{error.message}</span>
      {retry && (
        <button
          onClick={() => {
            close()
            retry()
          }}
        >
          Retry
        </button>
      )}
      <button aria-label="Close" onClick={close}>
        ×
      </button>
    </div>
  )
}
