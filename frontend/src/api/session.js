// The browser's session id, used to keep this browser's audit history apart
// from everyone else's on the shared demo server. Created once, then remembered
// in localStorage.

const STORAGE_KEY = 'reguard_session_id'

let memorySessionId = null

export function getSessionId() {
  if (memorySessionId) return memorySessionId

  try {
    let stored = localStorage.getItem(STORAGE_KEY)
    if (!stored) {
      stored = crypto.randomUUID()
      localStorage.setItem(STORAGE_KEY, stored)
    }
    memorySessionId = stored
  } catch {
    // Storage can be blocked (private mode, cookies off). Keep the id in memory
    // so the app still works, just without history surviving a reload.
    memorySessionId = crypto.randomUUID()
  }

  return memorySessionId
}
