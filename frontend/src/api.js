/**
 * api.js — fetch helpers for the FastAPI backend
 * ================================================
 * All requests go to /api/* which Vite proxies to http://localhost:8000
 * (see vite.config.js). This keeps the base URL out of every component.
 */

const BASE_URL = '/api'

async function get(path) {
  const res = await fetch(`${BASE_URL}${path}`)
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body.detail || `Request to ${path} failed (${res.status})`)
  }
  return res.json()
}

export const api = {
  /** Returns all data the SPA needs in a single request. */
  dashboard:          () => get('/dashboard'),

  /** Individual endpoints — available for targeted re-fetches. */
  overview:           () => get('/overview'),
  featureEngineering: () => get('/feature-engineering'),
  results:            () => get('/results'),
  featureImportance:  () => get('/feature-importance'),
  forecastChart:      () => get('/forecast-chart'),
  references:         () => get('/references'),
  significance:       () => get('/significance'),
}
