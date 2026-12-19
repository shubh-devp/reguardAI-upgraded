// Client for GET /api/metrics.
//
// The numbers are produced by the evaluation scripts in src/evaluation and served
// straight from their result files, so the dashboard cannot show anything the
// experiments did not measure.

import { getSessionId } from './session'

const METRICS_URL = (import.meta.env.VITE_API_URL || 'http://localhost:5000/api/audit').replace(
  /\/audit\/?$/,
  '/metrics',
)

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

export async function fetchMetrics() {
  const response = await fetch(METRICS_URL, { headers: { 'X-Session-Id': getSessionId() } })

  if (!response.ok) {
    throw new Error(await describeError(response))
  }

  return response.json()
}
