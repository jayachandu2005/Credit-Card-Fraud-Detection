import { clearRetainedDatasetFiles } from './workspaceFiles'

export type ApiResult<T = unknown> = {
  success?: boolean
  message?: string
  data?: T
  [key: string]: unknown
}

const API = (import.meta.env.VITE_API_URL || '/api/v1').replace(/\/+$/, '')
const WORKSPACE_STORAGE_KEY = 'fraudshield_temporary_workspace'
const CHAT_STORAGE_KEY = 'fraudshield_chat_temporary_workspace'

export class ApiError extends Error {
  constructor(message: string, public readonly status: number) {
    super(message)
    this.name = 'ApiError'
  }
}

export function getWorkspaceKey() {
  let key = sessionStorage.getItem(WORKSPACE_STORAGE_KEY)
  if (!key) {
    if (!globalThis.crypto?.getRandomValues) {
      throw new Error('Secure random workspace initialization is unavailable.')
    }
    const bytes = crypto.getRandomValues(new Uint8Array(32))
    key = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('')
    sessionStorage.setItem(WORKSPACE_STORAGE_KEY, key)
  }
  return key
}

export async function api<T = any>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers || {})
  headers.set('X-Workspace-Key', getWorkspaceKey())
  if (options.body && !(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }

  const response = await fetch(`${API}${path}`, {
    ...options,
    headers,
    credentials: 'omit',
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({ message: 'Request failed.' }))
    throw new ApiError(
      body.message || body.error || `Request failed (${response.status}).`,
      response.status,
    )
  }
  return response.json()
}

export async function downloadBlob(path: string): Promise<Blob> {
  const response = await fetch(`${API}${path}`, {
    headers: { 'X-Workspace-Key': getWorkspaceKey() },
    credentials: 'omit',
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({ message: 'Download failed.' }))
    throw new ApiError(body.message || body.error || 'Download failed.', response.status)
  }
  return response.blob()
}

export async function download(path: string, name: string) {
  const blob = await downloadBlob(path)
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 0)
}

export async function clearTemporaryWorkspace() {
  const workspaceKey = getWorkspaceKey()
  await api('/workspace', { method: 'DELETE' })
  clearRetainedDatasetFiles(workspaceKey)
  sessionStorage.removeItem(CHAT_STORAGE_KEY)
  sessionStorage.removeItem(WORKSPACE_STORAGE_KEY)
}

export function endTemporaryWorkspaceOnPageHide(event: PageTransitionEvent) {
  if (event.persisted || !navigator.sendBeacon) return
  const workspaceKey = sessionStorage.getItem(WORKSPACE_STORAGE_KEY)
  if (!workspaceKey) return
  const body = new Blob(
    [JSON.stringify({ workspace_key: workspaceKey })],
    { type: 'text/plain' },
  )
  navigator.sendBeacon(`${API}/workspace/end-session`, body)
}
