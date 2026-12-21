import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { App, DEFAULT_OPTIONS } from '../App';

function mockFetchForApp(streamHandler: () => Promise<unknown>) {
  return vi.fn().mockImplementation((url: string) => {
    if (url.includes('/health')) {
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => ({ status: 'ok', database: 'connected', redis: 'connected' }),
      });
    }
    if (url.includes('/documents')) {
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => [],
      });
    }
    if (url.includes('/metrics/summary')) {
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => ({
          total_queries: 0,
          cache_hit_ratio: 0,
          abstention_rate: 0,
          total_cost_usd: 0,
          avg_cost_per_1k_usd: 0,
          latencies: { p50_ms: 0, p95_ms: 0, p99_ms: 0 },
          stage_latencies_avg: {
            rewrite_ms: 0,
            dense_search_ms: 0,
            sparse_search_ms: 0,
            rerank_ms: 0,
          },
        }),
      });
    }
    if (url.includes('/query/stream')) {
      return streamHandler();
    }
    return Promise.resolve({
      ok: true,
      status: 200,
      json: async () => ({}),
    });
  });
}

describe('App integration regression tests', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('aligns default RRF weights with backend defaults (0.65 / 0.35)', () => {
    expect(DEFAULT_OPTIONS.weight_dense).toBe(0.65);
    expect(DEFAULT_OPTIONS.weight_sparse).toBe(0.35);
  });

  it.each([
    [
      'HTTP 400 error',
      () =>
        Promise.resolve({
          ok: false,
          status: 400,
          headers: new Headers(),
          json: async () => ({ detail: 'Bad query request' }),
        }),
      'Bad query request',
    ],
    [
      'HTTP 429 error',
      () =>
        Promise.resolve({
          ok: false,
          status: 429,
          headers: new Headers(),
          json: async () => ({ detail: 'Rate limit exceeded' }),
        }),
      'Rate limit exceeded',
    ],
    [
      'network error',
      () => Promise.reject(new TypeError('Failed to fetch')),
      'Failed to fetch',
    ],
  ])('recovers from %s without freezing isStreaming', async (_label, streamHandler, expectedError) => {
    vi.stubGlobal('fetch', mockFetchForApp(streamHandler));

    render(<App />);

    const textarea = screen.getByPlaceholderText(/پرسش خود را به زبان انگلیسی وارد کنید/);
    fireEvent.change(textarea, { target: { value: 'What was NVIDIA revenue?' } });

    const sendButton = screen.getByRole('button', { name: /ارسال/ });
    fireEvent.click(sendButton);

    await waitFor(() => {
      expect(screen.getByText(expectedError)).toBeInTheDocument();
    });

    // Send button is restored and Stop button is gone
    expect(screen.queryByRole('button', { name: /توقف/ })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /ارسال/ })).toBeInTheDocument();
  });

  it('resets options to DEFAULT_OPTIONS when switching presets so enable_agent and route_override are not stale', async () => {
    const fetchMock = mockFetchForApp(() =>
      Promise.resolve({
        ok: false,
        status: 400,
        headers: new Headers(),
        json: async () => ({ detail: 'test' }),
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);

    // Select multi-hop preset (sets enable_agent: true, route_override: 'MULTI_HOP_AGENTIC_RAG')
    fireEvent.click(screen.getByText('مقایسه چندمرحله‌ای'));

    // Now switch to prompt-injection preset (options: {})
    fireEvent.click(screen.getByText('آزمون گاردریل امنیتی'));

    // Send query and inspect payload sent to /api/v1/query/stream
    fireEvent.click(screen.getByRole('button', { name: /ارسال/ }));

    await waitFor(() => {
      const streamCall = fetchMock.mock.calls.find(([url]) =>
        String(url).includes('/query/stream')
      );
      expect(streamCall).toBeDefined();
      const payload = JSON.parse(streamCall![1].body);
      expect(payload.enable_agent).toBe(false);
      expect(payload.route_override).toBeNull();
      expect(payload.weight_dense).toBe(0.65);
      expect(payload.weight_sparse).toBe(0.35);
    });
  });
});
