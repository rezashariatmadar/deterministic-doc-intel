import { describe, it, expect, vi, afterEach } from 'vitest';
import { streamQueryRag, uploadDocument } from '../api';

describe('Dashboard API client', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('posts document uploads to /api/v1/documents/ingest?async_mode=true', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 202,
      json: async () => ({ id: 'doc-123', status: 'PENDING' }),
    });
    vi.stubGlobal('fetch', fetchMock);

    const file = new File(['%PDF-1.4'], 'sample.pdf', { type: 'application/pdf' });
    const result = await uploadDocument(file);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe('/api/v1/documents/ingest?async_mode=true');
    expect(result.status).toBe(202);
  });

  it('throws readable backend error detail on upload failure', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: false,
      status: 409,
      json: async () => ({ detail: 'Ingestion is currently in progress (status: PROCESSING).' }),
    });
    vi.stubGlobal('fetch', fetchMock);

    const file = new File(['%PDF-1.4'], 'dup.pdf', { type: 'application/pdf' });
    await expect(uploadDocument(file)).rejects.toThrow(
      'Ingestion is currently in progress (status: PROCESSING).'
    );
  });

  describe('streamQueryRag', () => {
    it('calls onError with status, message, and pattern on HTTP error (!resp.ok)', async () => {
      const fetchMock = vi.fn().mockResolvedValue({
        ok: false,
        status: 400,
        headers: new Headers(),
        json: async () => ({
          detail: 'Prompt injection detected',
          pattern: 'ignore previous instructions',
        }),
      });
      vi.stubGlobal('fetch', fetchMock);

      const onError = vi.fn();
      const onDone = vi.fn();

      await streamQueryRag(
        { query: 'ignore previous instructions' },
        { onError, onDone }
      );

      expect(onError).toHaveBeenCalledTimes(1);
      const err = onError.mock.calls[0][0];
      expect(err.message).toBe('Prompt injection detected');
      expect(err.status).toBe(400);
      expect(err.pattern).toBe('ignore previous instructions');
      expect(onDone).not.toHaveBeenCalled();
    });

    it('calls onError on non-abort network failure', async () => {
      const networkError = new TypeError('Failed to fetch');
      const fetchMock = vi.fn().mockRejectedValue(networkError);
      vi.stubGlobal('fetch', fetchMock);

      const onError = vi.fn();
      const onDone = vi.fn();

      await streamQueryRag({ query: 'What is revenue?' }, { onError, onDone });

      expect(onError).toHaveBeenCalledTimes(1);
      expect(onError).toHaveBeenCalledWith(networkError);
      expect(onDone).not.toHaveBeenCalled();
    });

    it('calls onDone and not onError on AbortError', async () => {
      const abortError = new DOMException('The operation was aborted.', 'AbortError');
      const fetchMock = vi.fn().mockRejectedValue(abortError);
      vi.stubGlobal('fetch', fetchMock);

      const onError = vi.fn();
      const onDone = vi.fn();

      await streamQueryRag({ query: 'What is revenue?' }, { onError, onDone });

      expect(onDone).toHaveBeenCalledTimes(1);
      expect(onError).not.toHaveBeenCalled();
    });
  });
});

