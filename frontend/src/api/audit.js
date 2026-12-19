// Client for the Reguard AI backend.
// The endpoint and request body are fixed by src/api/app.py.

import { getSessionId } from './session'

const AUDIT_URL = import.meta.env.VITE_API_URL || 'http://localhost:5000/api/audit'

// The backend sends {"error": ...}; show that message when it is there, and fall
// back to the plain status text when the body is not JSON.
async function describeError(response) {
  let body = null
  try {
    body = await response.json()
  } catch {
    // Body is not JSON, so keep the null default.
  }

  if (body && body.error) {
    const retryAfter = response.status === 429 ? response.headers.get('Retry-After') : null
    return retryAfter ? `${body.error} Try again in ${retryAfter} seconds.` : body.error
  }

  return response.statusText || `HTTP ${response.status}`
}

/**
 * Sends one clause to POST /api/audit and returns the pipeline result.
 *
 * @param {{ policyName: string, clauseText: string }} audit
 */
export async function runAudit({ policyName, fullText,clauseText }) {
  let response

  try {
    response = await fetch(AUDIT_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Session-Id': getSessionId() },
      body: JSON.stringify({
        policy_name: policyName,
        full_text: fullText || clauseText,
        clause_text: clauseText,
      }),
    })
  } catch {
    throw new Error('Could not reach the backend. Make sure the Flask server is running on port 5000.')
  }

  if (!response.ok) {
    throw new Error(await describeError(response))
  }

  return response.json()
}
