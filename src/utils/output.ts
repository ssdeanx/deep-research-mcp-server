import { resolve } from 'node:path';
import { mkdir, writeFile } from 'node:fs/promises';

/** Build a timestamped, slug-suffixed filename pair (report + learnings). */
export function buildOutputPaths(
  baseDir: string,
  query: string,
): { reportPath: string; learningsPath: string; timestamp: string } {
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const slug = query
    .slice(0, 60)
    .replace(/[^a-zA-Z0-9]+/g, '-')
    .replace(/-+$/, '')
    .toLowerCase();
  return {
    reportPath: resolve(baseDir, `${timestamp}_${slug}.md`),
    learningsPath: resolve(baseDir, `${timestamp}_learnings.json`),
    timestamp,
  };
}

/** Resolve the output directory from explicit param > env var > default. */
export function resolveOutputDir(explicit?: string, fallback?: string): string {
  if (explicit) return resolve(explicit);
  if (process.env.OUTPUT_DIR) return resolve(process.env.OUTPUT_DIR);
  return fallback ? resolve(fallback) : process.cwd();
}

/** Write both the markdown report and a learnings JSON sidecar. */
export async function writeResearchOutput(opts: {
  outputDir: string;
  query: string;
  report: string;
  learnings: string[];
  visitedUrls: string[];
  depth?: number;
  breadth?: number;
}): Promise<{ reportPath: string; learningsPath: string }> {
  const dir = resolve(opts.outputDir);
  await mkdir(dir, { recursive: true });

  const { reportPath, learningsPath } = buildOutputPaths(dir, opts.query);

  await writeFile(reportPath, opts.report, 'utf-8');
  await writeFile(
    learningsPath,
    JSON.stringify(
      {
        query: opts.query,
        depth: opts.depth,
        breadth: opts.breadth,
        goal: opts.query,
        learnings: opts.learnings,
        visitedUrls: opts.visitedUrls,
        timestamp: new Date().toISOString(),
        model: process.env.GEMINI_MODEL || 'gemini-2.5-flash',
      },
      null,
      2,
    ),
    'utf-8',
  );

  return { reportPath, learningsPath };
}
