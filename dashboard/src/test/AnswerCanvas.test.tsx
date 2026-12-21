import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, act } from '@testing-library/react';
import { AnswerCanvas } from '../components/AnswerCanvas';
import { ChatMessage } from '../types';

describe('AnswerCanvas Component', () => {
  afterEach(() => {
    vi.useRealTimers();
  });
  it('renders citation chips and unverified markers correctly', () => {
    const onSelectCitation = vi.fn();
    const messages: ChatMessage[] = [
      {
        id: 'msg-1',
        role: 'user',
        content: 'What was NVIDIA revenue in 2024?',
      },
      {
        id: 'msg-2',
        role: 'assistant',
        content: 'NVIDIA reported $60,922 million [1] but unverified claim [unverified: 2].',
        response: {
          answer: 'NVIDIA reported $60,922 million [1] but unverified claim [unverified: 2].',
          is_answerable: true,
          confidence_score: 0.95,
          latency_ms: 150.2,
          route_taken: 'FAST_TRACK_HYBRID_RAG',
          citations: [
            {
              source_id: 1,
              document_title: 'NVIDIA 10-K',
              page_start: 12,
              page_end: 12,
              section_path: 'Financials',
              supporting_quote: 'Total revenue was $60,922M.',
              source_type: 'document',
            },
          ],
          sources: [],
          candidate_facts: [],
          execution_trace: [],
        },
        cacheHit: true,
      },
    ];

    render(
      <AnswerCanvas
        messages={messages}
        inputValue=""
        onChangeInput={vi.fn()}
        onSendMessage={vi.fn()}
        onStopStreaming={vi.fn()}
        isStreaming={false}
        onSelectCitation={onSelectCitation}
      />
    );

    // Verify user message
    expect(screen.getByText('What was NVIDIA revenue in 2024?')).toBeInTheDocument();

    // Verify citation chip [1]
    const chip = screen.getByText('[1]');
    expect(chip).toBeInTheDocument();
    fireEvent.click(chip);
    expect(onSelectCitation).toHaveBeenCalledWith(1);

    // Verify unverified marker
    expect(screen.getByText('[unverified: 2]')).toBeInTheDocument();

    // Verify telemetry footer badge CACHE HIT
    expect(screen.getByText('CACHE HIT')).toBeInTheDocument();
    expect(screen.getByText('150.2 ms')).toBeInTheDocument();
  });

  it('renders blocked state when prompt injection detected', () => {
    const messages: ChatMessage[] = [
      {
        id: 'msg-inj',
        role: 'assistant',
        content: '',
        blockedPattern: 'ignore previous instructions',
      },
    ];

    render(
      <AnswerCanvas
        messages={messages}
        inputValue=""
        onChangeInput={vi.fn()}
        onSendMessage={vi.fn()}
        onStopStreaming={vi.fn()}
        isStreaming={false}
        onSelectCitation={vi.fn()}
      />
    );

    expect(screen.getByText(/تزریق پرامپت شناسایی و توسط گاردریل مسدود شد/)).toBeInTheDocument();
    expect(screen.getByText(/ignore previous instructions/)).toBeInTheDocument();
  });

  it('renders abstain state when is_answerable is false', () => {
    const messages: ChatMessage[] = [
      {
        id: 'msg-abstain',
        role: 'assistant',
        content: 'Insufficient information.',
        isAbstain: true,
      },
    ];

    render(
      <AnswerCanvas
        messages={messages}
        inputValue=""
        onChangeInput={vi.fn()}
        onSendMessage={vi.fn()}
        onStopStreaming={vi.fn()}
        isStreaming={false}
        onSelectCitation={vi.fn()}
      />
    );

    expect(screen.getByText(/عدم کفایت شواهد برای پاسخ مستند/)).toBeInTheDocument();
  });

  it('keeps citation popover open and clickable when moving cursor from chip to popover', () => {
    vi.useFakeTimers();
    const onSelectCitation = vi.fn();
    const messages: ChatMessage[] = [
      {
        id: 'msg-pop',
        role: 'assistant',
        content: 'Revenue was $60,922M [1].',
        response: {
          answer: 'Revenue was $60,922M [1].',
          is_answerable: true,
          confidence_score: 0.9,
          latency_ms: 100,
          citations: [
            {
              source_id: 1,
              document_title: 'NVIDIA 10-K',
              page_start: 12,
              page_end: 12,
              section_path: 'Financials',
              supporting_quote: 'Total revenue was $60,922M.',
              source_type: 'document',
            },
          ],
          sources: [],
          candidate_facts: [],
          execution_trace: [],
        },
      },
    ];

    render(
      <AnswerCanvas
        messages={messages}
        inputValue=""
        onChangeInput={vi.fn()}
        onSendMessage={vi.fn()}
        onStopStreaming={vi.fn()}
        isStreaming={false}
        onSelectCitation={onSelectCitation}
      />
    );

    const chip = screen.getByRole('button', { name: /\[1\]/ });
    fireEvent.mouseEnter(chip);

    const viewButton = screen.getByRole('button', { name: /مشاهده کامل قطعه در شواهد/ });
    expect(viewButton).toBeInTheDocument();

    // Move cursor off chip toward popover before timer expires
    fireEvent.mouseLeave(chip);
    act(() => {
      vi.advanceTimersByTime(50);
    });
    expect(screen.getByRole('button', { name: /مشاهده کامل قطعه در شواهد/ })).toBeInTheDocument();

    // Enter popover cancels close timer
    const popover = viewButton.closest('div')!;
    fireEvent.mouseEnter(popover);
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(screen.getByRole('button', { name: /مشاهده کامل قطعه در شواهد/ })).toBeInTheDocument();

    // Click button inside popover
    fireEvent.click(viewButton);
    expect(onSelectCitation).toHaveBeenCalledWith(1);
    expect(screen.queryByRole('button', { name: /مشاهده کامل قطعه در شواهد/ })).not.toBeInTheDocument();

    // Leaving both chip and popover closes popover after delay
    fireEvent.mouseEnter(chip);
    const reopened = screen.getByRole('button', { name: /مشاهده کامل قطعه در شواهد/ });
    fireEvent.mouseLeave(reopened.closest('div')!);
    act(() => {
      vi.advanceTimersByTime(200);
    });
    expect(screen.queryByRole('button', { name: /مشاهده کامل قطعه در شواهد/ })).not.toBeInTheDocument();
  });
});
