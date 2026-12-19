// Client for the saved-audit history endpoints in src/api/app.py.
// Every call carries the session id, so only this browser's audits are returned.

import { getSessionId } from './session'

const BASE = (import.meta.env.VITE_API_URL || 'http://localhost:5000/api/audit').replace(
  /\/audit\/?$/,
  '',
)

// Same handling as audit.js: show the server's message when the body has one.
async function describeError(response) {
  let body = null
  try {
    body = await response.json()
  } catch {
    // Body is not JSON, so keep the null default.
  }

  if (body && body.error) {
    return body.error
  }

  return response.statusText || `HTTP ${response.status}`
}

function sessionHeaders() {
  return { 'X-Session-Id': getSessionId() }
}

export async function listAudits() {
  const response = await fetch(`${BASE}/audits`, { headers: sessionHeaders() })

  if (!response.ok) {
    throw new Error(await describeError(response))
  }

  const body = await response.json()
  return body.runs
}

export async function getAudit(id) {
  const response = await fetch(`${BASE}/audits/${id}`, { headers: sessionHeaders() })

  if (!response.ok) {
    throw new Error(await describeError(response))
  }

  return response.json()
}

export async function deleteAudit(id) {
  const response = await fetch(`${BASE}/audits/${id}`, {
    method: 'DELETE',
    headers: sessionHeaders(),
  })

  if (!response.ok) {
    throw new Error(await describeError(response))
  }

  return response.json()
}
