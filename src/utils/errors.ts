/**
 * Centralized error classification helpers.
 */

/** Rate-limit / quota keywords returned by the Gemini API */
const RATE_LIMIT_PATTERNS = ['429', 'RESOURCE_EXHAUSTED', 'quota'] as const;

/** Returns `true` when `err` looks like an API rate-limit / quota error. */
export function isRateLimitError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? '');
  return RATE_LIMIT_PATTERNS.some(p => msg.includes(p));
}

/** Extract a human-readable snippet from a rate-limit error message. */
export function rateLimitSummary(err: unknown, fallback = 'quota exhausted'): string {
  const msg = err instanceof Error ? err.message : String(err ?? '');
  const retry = msg.match(/retry in [\d.]+s/i)?.[0];
  const model = msg.match(/model: ([\w-]+)/)?.[1];
  const parts: string[] = [];
  if (model) parts.push(`model: ${model}`);
  if (retry) parts.push(retry);
  return parts.length > 0 ? parts.join(', ') : fallback;
}
