import { resolve, dirname } from 'node:path';
import { mkdir, writeFile, copyFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

/** Path to the bundled report stylesheet. */
const STYLESHEET_SOURCE = resolve(__dirname, '../../src/assets/report-style.css');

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
}): Promise<{ reportPath: string; learningsPath: string; pdfPath?: string }> {
  const dir = resolve(opts.outputDir);
  await mkdir(dir, { recursive: true });

  const { reportPath, learningsPath } = buildOutputPaths(dir, opts.query);

  // Extract title from first H1 in report, or fall back to query
  const titleMatch = opts.report.match(/^#\s+(.+)$/m);
  const title = titleMatch?.[1]?.trim() ?? opts.query;

  // Build report with PDF frontmatter
  const reportWithFrontmatter = buildPdfFrontmatter(title) + opts.report;
  await writeFile(reportPath, reportWithFrontmatter, 'utf-8');

  // Ensure stylesheet is available next to report
  await ensureStylesheet(dir);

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

  // Generate PDF
  const pdfPath = await generatePdf(reportPath);

  return { reportPath, learningsPath, pdfPath };
}

/** Build YAML frontmatter for md-to-pdf with header/footer templates. */
function buildPdfFrontmatter(title: string): string {
  // Escape any quotes in the title for safe YAML embedding
  const safeTitle = title.replace(/"/g, '\\"');
  return `---
stylesheet: ./report-style.css
pdf_options:
  format: a4
  margin: 30mm 25mm
  printBackground: true
  headerTemplate: >-
    <style>
      section { width: 100%; font-size: 9px; font-family: Georgia, serif; color: #667; padding: 0 25mm; }
    </style>
    <section>
      <span>${safeTitle}</span>
    </section>
  footerTemplate: >-
    <section style="width:100%; font-size:9px; font-family:Georgia,serif; color:#666; text-align:center; padding:0 25mm;">
      <div>
        <span class="pageNumber"></span> / <span class="totalPages"></span>
      </div>
    </section>
---
`;
}

/** Ensure report-style.css exists in the output directory. */
async function ensureStylesheet(outputDir: string): Promise<void> {
  const dest = resolve(outputDir, 'report-style.css');
  if (!existsSync(dest) && existsSync(STYLESHEET_SOURCE)) {
    await copyFile(STYLESHEET_SOURCE, dest);
  }
}

/** Convert a markdown file to PDF using md-to-pdf. Returns PDF path or undefined on failure. */
async function generatePdf(mdPath: string): Promise<string | undefined> {
  try {
    const { mdToPdf } = await import('md-to-pdf');
    const pdfDest = mdPath.replace(/\.md$/, '.pdf');
    const pdf = await mdToPdf(
      { path: mdPath },
      { basedir: dirname(mdPath), dest: pdfDest },
    );
    return pdf?.filename ?? pdfDest;
  } catch (err) {
    // PDF generation is best-effort; log and continue
    console.error('[output] PDF generation failed:', err instanceof Error ? err.message : String(err));
    return undefined;
  }
}
