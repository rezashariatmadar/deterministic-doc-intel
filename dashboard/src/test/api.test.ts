import { describe, it, expect, vi, afterEach } from 'vitest';
import { uploadDocument } from '../api';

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
});

