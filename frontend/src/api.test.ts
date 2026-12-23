import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  api,
  clearTemporaryWorkspace,
  endTemporaryWorkspaceOnPageHide,
  getWorkspaceKey,
} from './api'

describe('anonymous workspace API', () => {
  beforeEach(() => {
    sessionStorage.clear()
    vi.restoreAllMocks()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('creates and reuses an opaque random key in this browser session', () => {
    const firstKey = getWorkspaceKey()

    expect(firstKey).toMatch(/^[a-f0-9]{64}$/)
    expect(getWorkspaceKey()).toBe(firstKey)
    expect(sessionStorage.getItem('fraudshield_temporary_workspace')).toBe(firstKey)
    expect(localStorage.getItem('fraudshield_temporary_workspace')).toBeNull()
  })

  it('sends the workspace key without cookies or credentials', async () => {
    const key = getWorkspaceKey()
    const fetch = vi.spyOn(window, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ success: true }), {
        headers: { 'Content-Type': 'application/json' },
      }),
    )

    await api('/datasets/history')

    expect(fetch).toHaveBeenCalledOnce()
    const [, options] = fetch.mock.calls[0]
    expect(options?.credentials).toBe('omit')
    expect(new Headers(options?.headers).get('X-Workspace-Key')).toBe(key)
  })

  it('clears server workspace state before forgetting its browser key', async () => {
    const key = getWorkspaceKey()
    sessionStorage.setItem('fraudshield_chat_temporary_workspace', '[{"role":"user","content":"test"}]')
    const fetch = vi.spyOn(window, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ success: true }), {
        headers: { 'Content-Type': 'application/json' },
      }),
    )

    await clearTemporaryWorkspace()

    expect(fetch).toHaveBeenCalledOnce()
    const [, options] = fetch.mock.calls[0]
    expect(options?.method).toBe('DELETE')
    expect(options?.credentials).toBe('omit')
    expect(new Headers(options?.headers).get('X-Workspace-Key')).toBe(key)
    expect(sessionStorage.getItem('fraudshield_temporary_workspace')).toBeNull()
    expect(sessionStorage.getItem('fraudshield_chat_temporary_workspace')).toBeNull()
  })

  it('requests best-effort server cleanup when the browser session ends', () => {
    const key = getWorkspaceKey()
    const sendBeacon = vi.fn().mockReturnValue(true)
    vi.stubGlobal('navigator', { sendBeacon })

    endTemporaryWorkspaceOnPageHide(new PageTransitionEvent('pagehide'))
    endTemporaryWorkspaceOnPageHide(new PageTransitionEvent('pagehide', { persisted: true }))

    expect(sendBeacon).toHaveBeenCalledOnce()
    expect(sendBeacon.mock.calls[0][0]).toBe('/api/v1/workspace/end-session')
    expect(sendBeacon.mock.calls[0][1]).toBeInstanceOf(Blob)
    expect(sessionStorage.getItem('fraudshield_temporary_workspace')).toBe(key)
  })
})
