/**
 * Safe incremental Markdown / LaTeX parser for progressive tutor streaming UI.
 * Prevents broken tables, unclosed code fences, or incomplete `$` / `$$` math
 * from producing malformed DOM or broken KaTeX while token deltas are in flight.
 */

export type IncrementalMarkdownBlock =
  | {
      kind: 'heading';
      level: number;
      content: string;
    }
  | {
      kind: 'code_block';
      language: string;
      code: string;
      isComplete: boolean;
    }
  | {
      kind: 'table';
      headers: string[];
      rows: string[][];
      isComplete: boolean;
    }
  | {
      kind: 'bullet_list';
      items: string[];
    }
  | {
      kind: 'ordered_list';
      items: string[];
    }
  | {
      kind: 'paragraph';
      content: string;
    }
  | {
      kind: 'pending_raw';
      reason: 'incomplete_math' | 'incomplete_table';
      content: string;
    };

const TABLE_SEP_RE = /^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*\|?)?\s*$/;
const HEADING_RE = /^(#{1,6})\s+(.+)$/;
const BULLET_RE = /^\s*[-*]\s+(.*)$/;
const ORDERED_RE = /^\s*\d+\.\s+(.*)$/;

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map((cell) => cell.trim());
}

/**
 * Find the byte/char index where an unclosed `$$...` or `$...` math expression begins
 * inside non-code text so KaTeX only receives complete delimiters.
 */
export function splitTrailingIncompleteMath(text: string): {
  safePrefix: string;
  incompleteTail: string;
} {
  let i = 0;
  let displayOpenIdx: number | null = null;
  let inlineOpenIdx: number | null = null;
  let inInlineCode = false;

  while (i < text.length) {
    const ch = text[i];

    // Skip escaped \$ inside text
    if (ch === '\\' && i + 1 < text.length && text[i + 1] === '$') {
      i += 2;
      continue;
    }

    // Track inline backticks only when not inside math
    if (displayOpenIdx === null && inlineOpenIdx === null && ch === '`') {
      inInlineCode = !inInlineCode;
      i += 1;
      continue;
    }
    if (inInlineCode) {
      i += 1;
      continue;
    }

    // Display math delimiter $$
    if (ch === '$' && i + 1 < text.length && text[i + 1] === '$') {
      if (inlineOpenIdx !== null) {
        // Close dangling inline state cleanly if $$ appears
        inlineOpenIdx = null;
      }
      if (displayOpenIdx === null) {
        displayOpenIdx = i;
      } else {
        displayOpenIdx = null;
      }
      i += 2;
      continue;
    }

    // Inline math delimiter $ (single)
    if (ch === '$') {
      if (displayOpenIdx !== null) {
        i += 1;
        continue;
      }
      if (inlineOpenIdx === null) {
        inlineOpenIdx = i;
      } else {
        inlineOpenIdx = null;
      }
      i += 1;
      continue;
    }

    // Inline math $...$ never spans newlines cleanly when unclosed on a prior line; keep single-line safety
    if (ch === '\n' && inlineOpenIdx !== null) {
      inlineOpenIdx = null;
    }

    i += 1;
  }

  const openIdx = displayOpenIdx !== null ? displayOpenIdx : inlineOpenIdx;
  if (openIdx === null) {
    return { safePrefix: text, incompleteTail: '' };
  }

  return {
    safePrefix: text.slice(0, openIdx),
    incompleteTail: text.slice(openIdx),
  };
}

function parseNonCodeChunk(
  text: string,
  hasTrailingNewline: boolean
): IncrementalMarkdownBlock[] {
  if (!text) return [];

  const blocks: IncrementalMarkdownBlock[] = [];
  const { safePrefix, incompleteTail } = splitTrailingIncompleteMath(text);

  if (safePrefix) {
    const lines = safePrefix.split('\n');
    let idx = 0;

    while (idx < lines.length) {
      const line = lines[idx];
      const trimmed = line.trim();

      if (!trimmed) {
        idx += 1;
        continue;
      }

      // 1. Heading line (# Title)
      const hMatch = HEADING_RE.exec(trimmed);
      if (hMatch) {
        blocks.push({
          kind: 'heading',
          level: hMatch[1].length,
          content: hMatch[2].trim(),
        });
        idx += 1;
        continue;
      }

      // 2. Table detection: requires header pipe row + separator row
      if (trimmed.includes('|') && trimmed.startsWith('|')) {
        if (idx + 1 < lines.length && TABLE_SEP_RE.test(lines[idx + 1].trim())) {
          const headers = splitTableRow(trimmed);
          const rows: string[][] = [];
          idx += 2;
          while (idx < lines.length) {
            const rowTrimmed = lines[idx].trim();
            if (!rowTrimmed || !rowTrimmed.includes('|')) {
              break;
            }
            const isLastLine = idx === lines.length - 1;
            const looksClosed =
              !isLastLine ||
              hasTrailingNewline ||
              (rowTrimmed.endsWith('|') && !incompleteTail);
            if (!looksClosed) {
              // Hold half-streamed last table row cleanly outside the <table> body
              break;
            }
            rows.push(splitTableRow(rowTrimmed));
            idx += 1;
          }
          blocks.push({
            kind: 'table',
            headers,
            rows,
            isComplete: idx < lines.length || (hasTrailingNewline && !incompleteTail),
          });
          // Render any held incomplete final pipe row safely
          if (idx === lines.length - 1 && lines[idx].trim().includes('|') && !incompleteTail) {
            blocks.push({
              kind: 'pending_raw',
              reason: 'incomplete_table',
              content: lines[idx],
            });
            idx += 1;
          }
          continue;
        }

        // First table pipe line before separator line arrives: hold safely if at tail
        if (idx === lines.length - 1 && !incompleteTail && !hasTrailingNewline) {
          blocks.push({
            kind: 'pending_raw',
            reason: 'incomplete_table',
            content: line,
          });
          idx += 1;
          continue;
        }
      }

      // 3. Bullet list (- item / * item)
      const bMatch = BULLET_RE.exec(line);
      if (bMatch) {
        const items: string[] = [];
        while (idx < lines.length) {
          const m = BULLET_RE.exec(lines[idx]);
          if (!m) break;
          if (m[1].trim()) {
            items.push(m[1].trim());
          }
          idx += 1;
        }
        if (items.length > 0) {
          blocks.push({ kind: 'bullet_list', items });
        }
        continue;
      }

      // 4. Numbered list (1. step)
      const oMatch = ORDERED_RE.exec(line);
      if (oMatch) {
        const items: string[] = [];
        while (idx < lines.length) {
          const m = ORDERED_RE.exec(lines[idx]);
          if (!m) break;
          if (m[1].trim()) {
            items.push(m[1].trim());
          }
          idx += 1;
        }
        if (items.length > 0) {
          blocks.push({ kind: 'ordered_list', items });
        }
        continue;
      }

      // 5. Display math block $$...$$ or standard paragraph lines
      const paraLines: string[] = [];
      let inDisplayBlock = false;
      while (idx < lines.length) {
        const cur = lines[idx];
        const curTrim = cur.trim();
        if (!curTrim && !inDisplayBlock) {
          break;
        }
        if (
          !inDisplayBlock &&
          paraLines.length > 0 &&
          (HEADING_RE.test(curTrim) ||
            BULLET_RE.test(cur) ||
            ORDERED_RE.test(cur) ||
            (curTrim.startsWith('|') && curTrim.includes('|')))
        ) {
          break;
        }
        const ddCount = (cur.match(/\$\$/g) || []).length;
        if (ddCount % 2 === 1) {
          inDisplayBlock = !inDisplayBlock;
        }
        paraLines.push(cur);
        idx += 1;
      }
      if (paraLines.length > 0) {
        blocks.push({
          kind: 'paragraph',
          content: paraLines.join('\n'),
        });
      }
    }
  }

  if (incompleteTail) {
    blocks.push({
      kind: 'pending_raw',
      reason: 'incomplete_math',
      content: incompleteTail,
    });
  }

  return blocks;
}

/**
 * Parse partial or complete streaming Markdown into safe UI blocks.
 */
export function parseIncrementalMarkdown(rawText: string): IncrementalMarkdownBlock[] {
  if (!rawText) return [];

  const blocks: IncrementalMarkdownBlock[] = [];
  const lines = rawText.split('\n');
  let bufferLines: string[] = [];
  let activeFence: { marker: string; lang: string; codeLines: string[] } | null = null;

  const flushBuffer = (endedWithNewline: boolean) => {
    if (bufferLines.length === 0) return;
    const chunk = bufferLines.join('\n');
    bufferLines = [];
    blocks.push(...parseNonCodeChunk(chunk, endedWithNewline));
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();

    if (activeFence === null) {
      const fenceMatch = /^(```+|~~~+)\s*([A-Za-z0-9_+-]*)\s*$/.exec(trimmed);
      if (fenceMatch) {
        flushBuffer(true);
        activeFence = {
          marker: fenceMatch[1].slice(0, 3),
          lang: fenceMatch[2] || '',
          codeLines: [],
        };
        continue;
      }
      bufferLines.push(line);
    } else {
      const closeMatch =
        trimmed.startsWith(activeFence.marker) &&
        trimmed.replace(new RegExp(`^${activeFence.marker[0]}+`), '').trim() === '';
      if (closeMatch) {
        blocks.push({
          kind: 'code_block',
          language: activeFence.lang,
          code: activeFence.codeLines.join('\n'),
          isComplete: true,
        });
        activeFence = null;
      } else {
        activeFence.codeLines.push(line);
      }
    }
  }

  if (activeFence !== null) {
    blocks.push({
      kind: 'code_block',
      language: activeFence.lang,
      code: activeFence.codeLines.join('\n'),
      isComplete: false,
    });
  } else {
    flushBuffer(rawText.endsWith('\n'));
  }

  return blocks;
}
