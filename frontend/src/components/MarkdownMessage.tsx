'use client';

import React from 'react';

interface MarkdownMessageProps {
  content: string;
}

export default function MarkdownMessage({ content }: MarkdownMessageProps) {
  const lines = (content || '').split('\n');
  const elements: React.ReactNode[] = [];
  let orderedItems: string[] = [];
  let bulletItems: string[] = [];
  let seqCounter = 0;

  const flushOrdered = (keyPrefix: string) => {
    if (orderedItems.length === 0) return;
    const startIndex = seqCounter + 1;
    const batch = orderedItems;
    seqCounter += batch.length;
    elements.push(
      <ol
        key={`${keyPrefix}-ol-${startIndex}`}
        start={startIndex}
        className="my-1.5 list-decimal space-y-1 pl-5 text-xs leading-relaxed text-slate-100"
      >
        {batch.map((item, idx) => (
          <li key={`${keyPrefix}-li-${startIndex + idx}`} value={startIndex + idx}>
            {item}
          </li>
        ))}
      </ol>
    );
    orderedItems = [];
  };

  const flushBullets = (keyPrefix: string) => {
    if (bulletItems.length === 0) return;
    const batch = bulletItems;
    elements.push(
      <ul
        key={`${keyPrefix}-ul-${elements.length}`}
        className="my-1 list-disc space-y-1 pl-5 text-xs leading-relaxed text-slate-200"
      >
        {batch.map((item, idx) => (
          <li key={`${keyPrefix}-bli-${idx}`}>{item}</li>
        ))}
      </ul>
    );
    bulletItems = [];
  };

  lines.forEach((rawLine, index) => {
    const line = rawLine.trim();
    if (!line) {
      flushOrdered(`line-${index}`);
      flushBullets(`line-${index}`);
      return;
    }

    const numMatch = line.match(/^\d+[.)]\s+(.*)$/);
    if (numMatch) {
      flushBullets(`line-${index}`);
      orderedItems.push(numMatch[1].replace(/\*\*/g, ''));
      return;
    }

    const bulletMatch = line.match(/^[-•*]\s+(.*)$/);
    if (bulletMatch) {
      flushOrdered(`line-${index}`);
      bulletItems.push(bulletMatch[1].replace(/\*\*/g, ''));
      return;
    }

    flushOrdered(`line-${index}`);
    flushBullets(`line-${index}`);
    seqCounter = 0;
    elements.push(
      <p key={`line-${index}`} className="my-1 text-xs leading-relaxed text-slate-100">
        {line.replace(/\*\*/g, '')}
      </p>
    );
  });

  flushOrdered('end');
  flushBullets('end');

  return <div className="space-y-1">{elements}</div>;
}