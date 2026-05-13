import { config } from 'dotenv';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { isInitializeRequest } from "@modelcontextprotocol/sdk/types.js";
import { z } from "zod";
import { research, writeFinalReport, type ResearchProgress, type ResearchOptions } from "./deep-research.js";
import { validateApiKey } from './ai/providers.js';
import { LRUCache } from 'lru-cache';
import { logger } from './logger.js';
import { resolveOutputDir, writeResearchOutput } from './utils/output.js';

// --- Module setup ---
const __dirname = fileURLToPath(new URL('.', import.meta.url));
config({ path: resolve(__dirname, '../.env.local'), override: false });

logger.info({ env: { hasGeminiKey: !!process.env.GEMINI_API_KEY } }, 'Environment check');

// --- Types ---
interface MCPResearchResult {
  content: { type: "text"; text: string }[];
  metadata: {
    learnings: string[];
    visitedUrls: string[];
    outputPath?: string;
    stats: {
      totalLearnings: number;
      totalSources: number;
      reportLength?: number;
      truncated?: boolean;
    };
    errors?: string[];
  };
  [key: string]: unknown;
}

// --- Cache ---
const MCP_CACHE_TTL_MS = Math.max(1000, Math.min(86_400_000, parseInt(process.env.PROVIDER_CACHE_TTL_MS || '600000', 10)));
const deepResearchCache = new LRUCache<string, MCPResearchResult>({ max: 50, ttl: MCP_CACHE_TTL_MS });

function hashKey(obj: unknown): string {
  try { return createHash('sha256').update(JSON.stringify(obj)).digest('hex'); }
  catch { return String(obj); }
}

// --- MCP Server factory (one per session) ---
function createMcpServer(): McpServer {
  const server = new McpServer({ name: "deep-research", version: "1.0.0" });

  // Register the deep research tool
  server.registerTool(
    "deepResearch_run",
    {
      title: "Deep Research",
      description: "Gemini-only deep research pipeline (Google Search grounding + URL context).",
      inputSchema: {
        query: z.string().min(1).describe("The research query to investigate"),
        language: z.string().optional().describe("Language for the final report output (e.g. 'German', 'English', 'Spanish'). Defaults to English."),
        depth: z.number().min(1).max(5).optional().describe("How deep to go in the research tree (1-5)"),
        breadth: z.number().min(1).max(5).optional().describe("How broad to make each research level (1-5)"),
        existingLearnings: z.array(z.string()).optional().describe("Optional learnings to build upon"),
        goal: z.string().optional().describe("Optional goal/brief to steer synthesis"),
        outputDir: z.string().optional().describe("Absolute path to save output report and learnings. Falls back to OUTPUT_DIR env var, then ./output/"),
        flags: z.object({ grounding: z.boolean().optional(), urlContext: z.boolean().optional() }).optional(),
      }
    },
    async ({ query, language, depth, breadth, existingLearnings = [], goal, outputDir }): Promise<MCPResearchResult> => {
      const cacheKey = hashKey({ query, language: language ?? '', depth, breadth, existingLearnings, goal: goal ?? '', outputDir: outputDir ?? '' });
      const cached = deepResearchCache.get(cacheKey);
      if (cached) { logger.info({ key: cacheKey.slice(0, 8), query }, '[mcp-cache] HIT'); return cached; }
      logger.info({ key: cacheKey.slice(0, 8), query }, '[mcp-cache] MISS');

      try {
        logger.info({ query }, 'Starting research');
        const result = await research({
          query,
          depth: depth ?? 3,
          breadth: breadth ?? 3,
          existingLearnings,
          onProgress: (progress: ResearchProgress) => {
            const depthPct = progress.totalDepth > 0 ? (progress.totalDepth - progress.currentDepth) / progress.totalDepth : 0;
            const breadthPct = progress.totalBreadth > 0 ? (progress.totalBreadth - progress.currentBreadth) / progress.totalBreadth : 0;
            const queriesPct = progress.totalQueries > 0 ? progress.completedQueries / progress.totalQueries : 0;
            const overall = Math.round(((depthPct + breadthPct + queriesPct) / 3) * 100);
            logger.info({ overall, progress }, 'Progress update');
          }
        } as ResearchOptions);

        logger.info({ query }, 'Research completed, generating report...');
        const researchErrors = result.errors ?? [];
        if (researchErrors.length > 0) logger.warn({ errors: researchErrors }, 'Research completed with errors');

        if (result.learnings.length === 0 && researchErrors.length > 0) {
          const errorSummary = researchErrors.join('\n- ');
          return {
            content: [{ type: "text", text: `Research failed — no learnings were collected.\n\nErrors:\n- ${errorSummary}\n\nTips: check API key/billing, reduce depth/breadth, or retry.` }],
            metadata: { learnings: [], visitedUrls: [], stats: { totalLearnings: 0, totalSources: 0 }, errors: researchErrors }
          };
        }

        const report = await writeFinalReport({ prompt: query, learnings: result.learnings, sourcedLearnings: result.sourcedLearnings, visitedUrls: result.visitedUrls, language });
        logger.info({ query }, 'Report generated');

        const resolvedOutputDir = resolveOutputDir(outputDir, resolve(__dirname, '../output'));
        const { reportPath: outputPath, learningsPath } = await writeResearchOutput({
          outputDir: resolvedOutputDir, query, report, learnings: result.learnings,
          visitedUrls: result.visitedUrls, depth: depth ?? 3, breadth: breadth ?? 3,
        });
        logger.info({ outputPath, learningsPath }, 'Output written');

        const MAX_INLINE = 4000;
        const truncated = report.length > MAX_INLINE;
        const inlineText = truncated
          ? report.slice(0, MAX_INLINE) + `\n\n---\n*Report truncated. Full report (${report.length} chars) saved to:*\n\`${outputPath}\``
          : report;

        const finalResult: MCPResearchResult = {
          content: [{ type: "text", text: inlineText }],
          metadata: {
            learnings: result.learnings, visitedUrls: result.visitedUrls, outputPath,
            stats: { totalLearnings: result.learnings.length, totalSources: result.visitedUrls.length, reportLength: report.length, truncated },
            ...(researchErrors.length > 0 ? { errors: researchErrors } : {}),
          }
        };
        deepResearchCache.set(cacheKey, finalResult);
        return finalResult;
      } catch (error) {
        const msg = error instanceof Error ? error.message : String(error);
        logger.error({ err: msg }, 'Error during research');
        return {
          content: [{ type: "text", text: `Error during deep research: ${msg}` }],
          metadata: { learnings: [], visitedUrls: [], stats: { totalLearnings: 0, totalSources: 0 }, errors: [msg] }
        };
      }
    }
  );

  // Capabilities resource
  server.registerResource(
    "capabilities", "mcp://capabilities",
    { title: "Server Capabilities", description: "Feature flags and environment info", mimeType: "application/json" },
    async (uri) => ({
      contents: [{
        uri: uri.href,
        text: JSON.stringify({
          name: "deep-research", version: "1.0.0",
          geminiModel: process.env.GEMINI_MODEL || "gemini-2.5-flash",
          googleSearchEnabled: (process.env.ENABLE_GEMINI_GOOGLE_SEARCH || 'true').toLowerCase() === 'true',
          urlContextEnabled: (process.env.ENABLE_URL_CONTEXT || 'true').toLowerCase() === 'true',
          functionsEnabled: (process.env.ENABLE_GEMINI_FUNCTIONS || 'false').toLowerCase() === 'true',
          codeExecEnabled: (process.env.ENABLE_GEMINI_CODE_EXECUTION || 'false').toLowerCase() === 'true',
          providerCacheTtlMs: MCP_CACHE_TTL_MS,
        })
      }]
    })
  );

  return server;
}

// --- HTTP transport layer ---
const transports: Record<string, StreamableHTTPServerTransport> = {};

function parseBody(req: IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => {
      try { resolve(JSON.parse(Buffer.concat(chunks).toString())); }
      catch (e) { reject(e); }
    });
    req.on('error', reject);
  });
}

async function handlePost(req: IncomingMessage, res: ServerResponse) {
  const body = await parseBody(req);
  const sessionId = req.headers['mcp-session-id'] as string | undefined;

  if (sessionId && transports[sessionId]) {
    await transports[sessionId].handleRequest(req, res, body);
    return;
  }

  if (!sessionId && isInitializeRequest(body)) {
    const transport = new StreamableHTTPServerTransport({
      sessionIdGenerator: () => randomUUID(),
      onsessioninitialized: (sid) => {
        logger.info({ sessionId: sid }, 'Session initialized');
        transports[sid] = transport;
      },
    });
    transport.onclose = () => {
      const sid = transport.sessionId;
      if (sid && transports[sid]) {
        logger.info({ sessionId: sid }, 'Session closed');
        delete transports[sid];
      }
    };
    const server = createMcpServer();
    await server.connect(transport);
    await transport.handleRequest(req, res, body);
    return;
  }

  res.writeHead(400, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify({ jsonrpc: '2.0', error: { code: -32000, message: 'Bad Request: No valid session ID provided' }, id: null }));
}

async function handleGet(req: IncomingMessage, res: ServerResponse) {
  const sessionId = req.headers['mcp-session-id'] as string | undefined;
  if (!sessionId || !transports[sessionId]) {
    res.writeHead(400, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: 'Invalid or missing session ID' }));
    return;
  }
  await transports[sessionId].handleRequest(req, res);
}

async function handleDelete(req: IncomingMessage, res: ServerResponse) {
  const sessionId = req.headers['mcp-session-id'] as string | undefined;
  if (sessionId && transports[sessionId]) {
    await transports[sessionId].handleRequest(req, res);
    delete transports[sessionId];
    return;
  }
  res.writeHead(200);
  res.end();
}

// --- HTTP Server ---
const PORT = parseInt(process.env.PORT || '3000', 10);

const httpServer = createServer(async (req, res) => {
  // CORS
  res.setHeader('Access-Control-Allow-Origin', process.env.CORS_ORIGIN || '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, mcp-session-id');
  res.setHeader('Access-Control-Expose-Headers', 'Mcp-Session-Id');

  if (req.method === 'OPTIONS') { res.writeHead(204); res.end(); return; }

  const url = new URL(req.url ?? '/', `http://${req.headers.host ?? 'localhost'}`);

  // Health check
  if (url.pathname === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: 'ok', sessions: Object.keys(transports).length }));
    return;
  }

  // MCP endpoint
  if (url.pathname === '/mcp') {
    try {
      if (req.method === 'POST') return await handlePost(req, res);
      if (req.method === 'GET') return await handleGet(req, res);
      if (req.method === 'DELETE') return await handleDelete(req, res);
      res.writeHead(405); res.end('Method not allowed');
    } catch (error) {
      logger.error({ err: error }, 'Error handling MCP request');
      if (!res.headersSent) {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ jsonrpc: '2.0', error: { code: -32603, message: 'Internal server error' }, id: null }));
      }
    }
    return;
  }

  res.writeHead(404); res.end('Not found');
});

// --- Startup ---
validateApiKey()
  .then((info) => {
    const tierLabel = info.tier === 'free' ? '⚠️  FREE TIER' : info.tier === 'paid' ? '✅ PAID TIER' : 'ℹ️  UNKNOWN TIER';
    logger.info({ model: info.model, tier: info.tier, quotaLimits: info.quotaLimits }, `API key validated — ${tierLabel}`);
    if (info.tier === 'free') logger.warn('Free-tier keys have severe rate limits. See: https://ai.google.dev/pricing');
  })
  .catch((err: Error) => {
    logger.error({ err: err.message }, 'API key validation failed — server will start but requests may fail');
  })
  .finally(() => {
    httpServer.listen(PORT, () => {
      logger.info({ port: PORT, endpoint: `/mcp`, health: `/health` }, 'MCP Streamable HTTP server running');
    });
  });

// Graceful shutdown
process.on('SIGINT', async () => {
  logger.info('Shutting down...');
  for (const sid of Object.keys(transports)) {
    try { await transports[sid]?.close(); delete transports[sid]; } catch { /* ignore */ }
  }
  httpServer.close(() => process.exit(0));
});
process.on('SIGTERM', () => process.emit('SIGINT' as any));
