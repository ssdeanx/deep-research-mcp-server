import { compact, escape as lodashEscape } from 'lodash-es';
import { LRUCache } from 'lru-cache';
import pLimit from 'p-limit'; // Concurrency limiter
import { z } from 'zod';

import { callGeminiProConfigurable, generateBatch, generateBatchWithTools, trimPrompt } from './ai/providers.js';
import { RecursiveCharacterTextSplitter, SemanticTextSplitter } from './ai/text-splitter.js';
import { OutputManager } from './output-manager.js';
import { generateGeminiPrompt, learningPromptTemplate, serpQueryPromptTemplate, systemPrompt } from './prompt.js';
import { SourcedLearning } from './types.js';
import { extractJsonFromText, isValidJSON, safeParseJSON, stringifyJSON } from './utils/json.js';
import { isRateLimitError, rateLimitSummary } from './utils/errors.js';
import { sanitizeReportContent } from './utils/sanitize.js';

const output = new OutputManager();


// Rename your local type to avoid conflict
export interface ResearchResult {
  content: string;
  sources: string[];
  methodology: string;
  limitations: string;
  citations: { reference: string; context?: string }[];
  learnings: string[];
  sourcedLearnings: SourcedLearning[];
  visitedUrls: string[];
  firecrawlResults: SearchResponse; // Use actual Firecrawl type
  analysis: string;
  errors?: string[]; // Surfaced errors (e.g. rate limits) for caller visibility
}

export interface ProcessResult {
  analysis: string;
  content: string;
  sources: string[];
  methodology: string;
  limitations: string;
  citations: string[];
  learnings: string[];
  sourcedLearnings: SourcedLearning[];
  visitedUrls: string[];
  firecrawlResults: SearchResponse;
  errors?: string[];
}

export interface ResearchProgress {
  [key: string]: unknown; // Add index signature
  currentQuery?: string;
  currentDepth: number;
  totalDepth: number;
  currentBreadth: number;
  totalBreadth: number;
  totalQueries: number;
  completedQueries: number;
  progressMsg?: string;
}

export interface researchProgress {
  progressMsg: string;
}

// Configuration from environment variables
const {GEMINI_API_KEY} = process.env;
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-2.5-flash"; // Default to gemini-pro

const CONCURRENCY_LIMIT = parseInt(process.env.CONCURRENCY_LIMIT || "5", 10); // Default to 5

if (!GEMINI_API_KEY) {
  throw new Error('GEMINI_API_KEY environment variable is not set');
}


const ConcurrencyLimit = CONCURRENCY_LIMIT;

// take en user query, return a list of SERP queries
const SerpQuerySchema = z.object({
  query: z.string(),
  researchGoal: z.string(),

});

type SerpQuery = { query: string; researchGoal: string; };

const DEFAULT_NUM_QUERIES = 3;

// Create an LRU cache instance
const serpQueryCache = new LRUCache<string, SerpQuery[]>({
  max: 50, // Maximum number of items in the cache
});

// Create LRU cache for final reports
const reportCache = new LRUCache<string, { __returned: string; __abortController: AbortController; __staleWhileFetching: undefined }>({ // Cache stores report strings

  max: 20, // Adjust max size as needed
});

function logResearchProgress(progressData: ResearchProgress) {
  try {
    const prettyJson = JSON.stringify(progressData, null, 2);
    output.log("Progress:", JSON.parse(prettyJson)); // Parse before logging
  } catch (e) {
    output.log("Log error:", { error: e instanceof Error ? e.message: String(e) });
    output.log("Raw data:", { data: progressData });
  }
}

function cacheSearchResults(query: string, results: unknown) {
  const minifiedResultsJson = stringifyJSON(results); // Minified for efficient storage

  if (minifiedResultsJson) {
    // ... code to store minifiedResultsJson in your cache (e.g., LRUCache) ...
    output.log(`Cached results for query: "${query}" (JSON length: ${minifiedResultsJson.length})`);
  } else {
    output.log("Error stringifying search results for caching.");
    // Handle caching error
  }
}

async function generateSerpQueries({
  query: rawQuery,
  numQueries = DEFAULT_NUM_QUERIES,
  learnings = [],
  researchGoal = "Initial query",
  initialQuery,
  depth = 1,
  breadth = 1,
}: {
  query: string;
  numQueries?: number;
  learnings?: string[];
  researchGoal?: string;
  initialQuery?: string;
  depth?: number;
  breadth?: number;
}): Promise<SerpQuery[]> {
  try {
    // 1. Create a cache key
    let cacheKey: string;
    try {
      const keyObject: Record<string, unknown> = { rawQuery, numQueries, researchGoal, initialQuery, depth, breadth };

      // Omit default values from the cache key
      if (numQueries === DEFAULT_NUM_QUERIES) {
        delete keyObject.numQueries;
      }
      if (researchGoal === "Initial query") {
        delete keyObject.researchGoal;
      }
      if (initialQuery === rawQuery) {
        delete keyObject.initialQuery;
      } // Assuming initialQuery defaults to rawQuery
      if (depth === 1) {
        delete keyObject.depth;
      }
      if (breadth === 1) {
        delete keyObject.breadth;
      }

      // Hash the learnings array (example using a simple hash function)
      const learningsHash = learnings.length > 0 ? String(learnings.reduce((acc, val) => acc + val.charCodeAt(0), 0)) : '';
      keyObject.learningsHash = learningsHash;

      cacheKey = JSON.stringify(keyObject);
    } catch (e) {
      output.log("Error creating cache key:", { error: e instanceof Error ? e.message : 'Unknown error' });
      cacheKey = rawQuery; // Fallback to a simple key
    }

    // 2. Check if the result is in the cache
    try {
      const cachedResult = serpQueryCache.get(cacheKey);
      if (cachedResult) {
        output.log('Cache hit:', { key: cacheKey });
        return cachedResult;
      }
    } catch (e) {
      output.log('Cache error:', { error: e instanceof Error ? e.message : 'Unknown cache error' });
    }

    output.log(`Generating SERP queries for key: ${cacheKey}`);
    const query = lodashEscape(rawQuery);
    const sanitizedLearnings = Array.isArray(learnings) ? learnings.map(lodashEscape) : [];
    const prompt = serpQueryPromptTemplate
      .replace('{{query}}', query)
      .replace('{{numQueries}}', String(numQueries))
      .replace('{{researchGoal}}', researchGoal || "General Research")
      .replace('{{initialQuery}}', initialQuery || rawQuery)
      .replace('{{depth}}', depth?.toString() || "1")
      .replace('{{breadth}}', breadth?.toString() || "1");
    let learningsString = '';
    if (Array.isArray(sanitizedLearnings) && sanitizedLearnings.length > 0) {
      learningsString = sanitizedLearnings.join('\n');
    }
    const finalPrompt = prompt.replace('{{learnings.join("\\n")}}', learningsString);
    output.log(`generateSerpQueries prompt: ${finalPrompt}`);
    let jsonString: string = '{}';
    try {
      const geminiText = await callGeminiProConfigurable(finalPrompt, { json: true });
      output.log(`[DEBUG] SERP raw response (first 500 chars): ${typeof geminiText === 'string' ? geminiText.substring(0, 500) : 'NOT A STRING'}`);
      if (typeof geminiText === 'string') {
        jsonString = geminiText;
      } else {
        output.log('Error: Gemini response text is not a string or is missing.');
      }
    } catch (err) {
      if (isRateLimitError(err)) {
        output.log('Rate limit exceeded during SERP query generation', { detail: rateLimitSummary(err) });
        throw err;
      }
      const errMsg = err instanceof Error ? err.message : String(err);
      output.log('Gemini error:', { error: errMsg });
      jsonString = '{}';
    }
    if (!isValidJSON(jsonString)) {
      output.log("Gemini returned non-JSON text; attempting JSON extraction.");
    }
    const rawQueriesJSON = extractJsonFromText(jsonString);
    let serpQueries: SerpQuery[] = [];

    // Handle both array format and { queries: [...] } object format
    const queriesArray = rawQueriesJSON
      ? (Array.isArray(rawQueriesJSON) ? rawQueriesJSON : rawQueriesJSON?.queries ?? null)
      : null;

    if (queriesArray && Array.isArray(queriesArray)) {
      serpQueries = queriesArray
        .slice(0, numQueries)
        .map((rawQuery: unknown) => {
          const queryValue = ((): unknown => {
            if (typeof rawQuery === 'object' && rawQuery !== null && 'query' in rawQuery) {
              const q = (rawQuery as { query?: unknown }).query;
              return typeof q === 'string' ? q : q != null ? String(q) : '';
            }
            return rawQuery;
          })();
          const parsed = SerpQuerySchema.safeParse({
            query: typeof queryValue === 'string' ? queryValue : String(queryValue ?? ''),
            researchGoal,
          });
          return parsed.success ? (parsed.data as SerpQuery) : null;
        })
        .filter(Boolean) as SerpQuery[];
    } else {
      output.log('Failed to generate or parse SERP queries from Gemini response, using fallback to empty array.');
      serpQueries = [];
    }

    // 4. Store the result in the cache
    // Also persist a minified copy via cacheSearchResults for observability
    try {
      cacheSearchResults(rawQuery, serpQueries);
    } catch (e) {
      output.log("cacheSearchResults error:", { error: e instanceof Error ? e.message : 'Unknown error' });
    }
    try {
      serpQueryCache.set(cacheKey, serpQueries);
      output.log(`Cached SERP queries for key: ${cacheKey}`);
    } catch (e) {
      output.log("Error setting to cache:", { error: e instanceof Error ? e.message : 'Unknown error' });
    }

    return serpQueries;

  } catch (error) {
    if (isRateLimitError(error)) {
      output.log('Rate limit exceeded in generateSerpQueries', { detail: rateLimitSummary(error) });
      throw error;
    }
    output.log('Error in generateSerpQueries:', { error: error instanceof Error ? error.message : String(error) });
    return []; // Return an empty array in case of non-rate-limit errors
  }
}

// Update splitter initialization to use provider configuration
const createResearchSplitter = () => {
  return new RecursiveCharacterTextSplitter({
    chunkSize: 140,
    chunkOverlap: 20,
    separators: ['\n\n', '\n', ' ']
  });

};



// Update processSerpResult to use provider-sanctioned splitter

async function processSerpResult({
  query,
  result,
  numLearnings = 3,
}: {
  query: string;
  result: SearchResponse;
  numLearnings?: number;
}): Promise<{ learnings: string[]; followUpQuestions: string[]; }> {
  const contents = compact(result.data.map(item => item.markdown ?? ''));
  const resolvedContents = await Promise.all(contents);

  const urls = compact(result.data.map(item => item.url));
  output.log(`Ran ${query}, found ${contents.length} contents and ${urls.length} URLs:`, { urls });

  // Use provider-approved text splitter
  const splitter = createResearchSplitter();
  let chunks: string[] = [];

  // Add proper error handling for splitter failures
  try {
    chunks = await splitter.splitText(resolvedContents.join("\n\n"));
  } catch (error) {
    output.log(`Text splitting failed: ${error}`);
    return { learnings: [], followUpQuestions: [] };

  }



  // Process each chunk with the LLM (batched)
  const firstUrl = result?.data?.[0]?.url;
  let derivedTitle = 'No Title';
  if (typeof firstUrl === 'string') {
    try {
      derivedTitle = new URL(firstUrl).hostname || firstUrl;
    } catch {
      derivedTitle = firstUrl;
    }
  }

  const prompts = chunks.map((chunk) =>
    learningPromptTemplate
      .replace("{{query}}", query)
      .replace("{{title}}", derivedTitle)
      .replace("{{url}}", typeof firstUrl === 'string' ? firstUrl : "No URL")
      .replace("{{content}}", chunk)
  );
  const batchResults = await generateBatchWithTools(prompts, [{ googleSearch: {} }]);
  const learnings: string[] = [];
  for (const br of batchResults) {
    const text = await br.response.text();
    const parsedResult = z.object({
      learnings: z.array(z.string()),
      followUpQuestions: z.array(z.string()),
    }).safeParse(JSON.parse(text));
    if (parsedResult.success) {

      learnings.push(...(parsedResult.data.learnings ?? []));

    }
  }

  return { learnings: learnings.slice(0, numLearnings) ?? [], followUpQuestions: [] };
}

// Insert helper functions before writeFinalReport

// Limit learnings to fit within a reasonable prompt window (~30K chars target)
function truncateLearnings(learnings: string[], maxChars = 30000): string[] {
  const result: string[] = [];
  let totalChars = 0;
  for (const learning of learnings) {
    if (totalChars + learning.length > maxChars) break;
    result.push(learning);
    totalChars += learning.length;
  }
  return result;
}

// Generate a structured academic outline from the prompt and learnings
async function generateOutline(prompt: string, learnings: string[]): Promise<string> {
  try {
    const { OutlineJsonSchema: schema } = await import('./types.js');
    const truncated = truncateLearnings(learnings);
    const outlinePrompt = `${systemPrompt()}\n\nYou are structuring an academic research paper. Based on the research question and findings below, generate a detailed outline as JSON with an 'outline' array of section headings.\n\nRequirements:\n- Follow academic paper structure: Introduction, Literature Review/Background, Methodology (if applicable), Findings/Analysis (multiple sections), Discussion, Conclusion\n- Each entry should be a descriptive section heading\n- Organize findings thematically, not as a flat list\n- Do NOT include a "Key Learnings" or "Key Findings" section that merely lists bullet points\n\nResearch Question: ${prompt}\nFindings:\n${truncated.join("\n")}`;
    const json = await callGeminiProConfigurable(outlinePrompt, { json: true, schema });
    let parsed: { outline?: string[] } = {};
    try {
      parsed = JSON.parse(json) as { outline?: string[] };
    } catch (parseErr) {
      output.log('Failed to parse outline JSON, attempting extraction', { raw: json?.slice(0, 200) });
      parsed = extractJsonFromText(json) as { outline?: string[] } ?? {};
    }
    const outline = Array.isArray(parsed.outline) ? parsed.outline : [];
    return outline.length ? outline.join('\n') : 'Outline could not be generated.';
  } catch (error) {
    output.log('Error in generateOutline:', { error: error instanceof Error ? error.message : String(error) });
    return 'Outline could not be generated.';
  }
}

// Write academic report body from outline and learnings with inline citations
async function writeReportFromOutline(outline: string, learnings: string[], urls: string[], sourcedLearnings?: SourcedLearning[]): Promise<{ body: string; bibliography: string[] }> {
  const cleanOutline = sanitizeReportContent(outline);
  const truncated = truncateLearnings(learnings);
  const cleanLearnings = truncated.map(sanitizeReportContent);

  // Build a deduplicated numbered source list from sourced learnings
  const uniqueUrls = Array.from(new Set([
    ...(sourcedLearnings ?? []).map(sl => sl.sourceUrl),
    ...urls,
  ])).filter(Boolean);
  const numberedUrls = uniqueUrls.map((url, i) => `[${i + 1}] ${url}`).join('\n');

  // Format sourced learnings with their source attribution so the LLM knows the provenance
  let findingsSection: string;
  if (sourcedLearnings && sourcedLearnings.length > 0) {
    const urlToIndex = new Map(uniqueUrls.map((url, i) => [url, i + 1]));
    findingsSection = sourcedLearnings
      .map(sl => `- ${sanitizeReportContent(sl.text)} [source: ${urlToIndex.get(sl.sourceUrl) ?? '?'}]`)
      .join('\n');
  } else {
    findingsSection = cleanLearnings.join('\n');
  }

  try {
    const { SectionsJsonSchema: schema } = await import('./types.js');
    const reportPrompt = `${systemPrompt()}\n\nYou are writing the body of an academic research paper. Use the outline and research findings below to produce well-structured prose.\n\n**Citation Requirements:**\n- Use numbered inline citations in the format [1], [2], [3] etc. referring to the source list below\n- Each finding is annotated with [source: n] indicating which source it came from. Use that number as the citation.\n- Place citations at the end of the sentence or clause they support\n- Every factual claim must have at least one citation\n- Only cite sources that are actually referenced in the findings\n\n**Writing Style (STRICT):**\n- Write in flowing, connected paragraphs. Do NOT use bullet points or numbered lists anywhere in the body.\n- Never use em dashes (\u2014 or --). Use commas, semicolons, parentheses, or separate sentences instead.\n- Synthesize and analyze; do not merely list facts.\n- Write in an analytical, scholarly tone with proper transitions between ideas.\n\n**Output Format:**\nReturn JSON with 'sections' (array of markdown strings, one per outline section) and 'citations' (array of strings in the format "[n] URL" for all sources actually cited in the text).\n\nOutline:\n${cleanOutline}\n\nResearch Findings (with source annotations):\n${findingsSection}\n\nSource List:\n${numberedUrls}`;
    const json = await callGeminiProConfigurable(reportPrompt, { json: true, schema });
    let parsed: { sections?: string[]; citations?: string[] } = {};
    try {
      parsed = JSON.parse(json) as { sections?: string[]; citations?: string[] };
    } catch (parseErr) {
      output.log('Failed to parse report JSON, attempting extraction', { raw: json?.slice(0, 200) });
      parsed = extractJsonFromText(json) as { sections?: string[]; citations?: string[] } ?? {};
    }
    const body = (parsed.sections ?? []).join('\n\n');
    const bibliography = parsed.citations ?? uniqueUrls.map((url, i) => `[${i + 1}] ${url}`);
    return { body: body || 'Report could not be generated.', bibliography };
  } catch (error) {
    output.log('Error in writeReportFromOutline:', { error: error instanceof Error ? error.message : String(error) });
    return { body: 'Report could not be generated.', bibliography: uniqueUrls.map((url, i) => `[${i + 1}] ${url}`) };
  }
}

// New helper function to generate a summary from the learnings (schema-based)
async function generateSummary(learnings: string[]): Promise<string> {
  try {
    const { SummaryJsonSchema: schema } = await import('./types.js');
    const truncated = truncateLearnings(learnings);
    const summaryPrompt = `${systemPrompt()}\n\nReturn JSON with a single 'summary' string (a concise abstract paragraph, no bullet points, no em dashes) for the following learnings:\nLearnings:\n${truncated.join("\n")}`;
    const json = await callGeminiProConfigurable(summaryPrompt, { json: true, schema });
    let parsed: { summary?: string } = {};
    try {
      parsed = JSON.parse(json) as { summary?: string };
    } catch (parseErr) {
      output.log('Failed to parse summary JSON, attempting extraction', { raw: json?.slice(0, 200) });
      parsed = extractJsonFromText(json) as { summary?: string } ?? {};
    }
    return typeof parsed.summary === 'string' ? parsed.summary : 'Summary could not be generated.';
  } catch (error) {
    output.log('Error in generateSummary:', { error: error instanceof Error ? error.message : String(error) });
    return 'Summary could not be generated.';
  }
}

// New helper function to generate a title from the prompt and learnings
async function generateTitle(prompt: string, learnings: string[]): Promise<string> {
  try {
    const { TitleJsonSchema: schema } = await import('./types.js');
    // Title only needs a few learnings for context
    const truncated = truncateLearnings(learnings, 5000);
    const titlePrompt = `${systemPrompt()}\n\nReturn JSON with a single 'title' for a research report based on the prompt and learnings:\nPrompt: ${prompt}\nLearnings:\n${truncated.join("\n")}`;
    const json = await callGeminiProConfigurable(titlePrompt, { json: true, schema });
    let parsed: { title?: string } = {};
    try { parsed = JSON.parse(json) as { title?: string }; } catch {
      parsed = extractJsonFromText(json) as { title?: string } ?? {};
    }
    return typeof parsed.title === 'string' ? parsed.title : prompt;
  } catch (error) {
    output.log('Error in generateTitle:', { error: error instanceof Error ? error.message : String(error) });
    return prompt;
  }
}

interface DeepResearchOptions {
  query: string;
  breadth: number;
  depth: number;
  learnings?: string[];
  visitedUrls?: string[];
  onProgress?: (progress: ResearchProgress) => void;
  reportProgress?: (progress: ResearchProgress) => void;
  initialQuery?: string;
  researchGoal?: string;
}

const DEFAULT_DEPTH = 2;
const DEFAULT_BREADTH = 5;

async function deepResearch({
  query,
  depth = DEFAULT_DEPTH,
  breadth = DEFAULT_BREADTH,
  learnings: initialLearnings = [],
  visitedUrls: initialVisitedUrls = [],
  onProgress,
  reportProgress = (progress: ResearchProgress) => {
    output.log('Research Progress:', progress);
  },
  initialQuery = query,
  researchGoal = "Deep dive research",
}: DeepResearchOptions): Promise<ResearchResult> {
  let visitedUrls = [...initialVisitedUrls];
  let learnings = [...initialLearnings];
  // Initialize progress object
  let progress: ResearchProgress = {
    currentDepth: depth,
    totalDepth: depth,
    currentBreadth: breadth,
    totalBreadth: breadth,
    totalQueries: breadth * depth,
    completedQueries: 0,
  };

  if (depth <= 0) {
    output.log('Reached research depth limit.');
    return { content: '', sources: [], methodology: '', limitations: '', citations: [], learnings: [], sourcedLearnings: [], visitedUrls: [], firecrawlResults: { metadata: {} } as SearchResponse, analysis: '' };
  }

  if (visitedUrls.length > 20) {
    output.log('Reached visited URLs limit.');
    return { content: '', sources: [], methodology: '', limitations: '', citations: [], learnings: [], sourcedLearnings: [], visitedUrls: [], firecrawlResults: { metadata: {} } as SearchResponse, analysis: '' };
  }

  let serpQueries: SerpQuery[];
  try {
    serpQueries = await generateSerpQueries({
      query,
      numQueries: breadth,
      learnings,
      researchGoal,
      initialQuery,
      depth,
      breadth,
    });
  } catch (serpError) {
    output.log('generateSerpQueries failed', { error: serpError instanceof Error ? serpError.message : String(serpError) });
    return {
      content: '', sources: [], methodology: '', limitations: '', citations: [],
      learnings: [], sourcedLearnings: [], visitedUrls: [],
      firecrawlResults: { metadata: {} } as SearchResponse, analysis: '',
      errors: isRateLimitError(serpError)
        ? [`Rate limit exceeded during SERP query generation: ${rateLimitSummary(serpError)}`]
        : [`SERP query generation failed: ${(serpError instanceof Error ? serpError.message : String(serpError)).substring(0, 150)}`],
    };
  }

  const limit = pLimit(ConcurrencyLimit);
  const limitedProcessResult = async (serpQuery: SerpQuery): Promise<ProcessResult> => {
    output.log(`Processing serp query: ${serpQuery.query}...`);
    let newLearnings: string[] = [];
    let newSourcedLearnings: SourcedLearning[] = [];
    let newUrls: string[] = [];
    try {
      output.log(`Generating Gemini prompt for query: ${serpQuery.query}...`);
      const prompt = generateGeminiPrompt({ query: serpQuery.query, researchGoal: serpQuery.researchGoal, learnings });
      output.log(`Gemini Prompt: ${prompt.substring(0, 200)}...`); // Log first 200 chars of prompt
      // On Gemini 2.x, JSON mode + Google Search grounding are incompatible.
      // Use grounding (for real web results) without JSON mode; processGeminiResponse handles text->JSON extraction.
      const geminiResponseText = await callGeminiProConfigurable(prompt, { tools: [{ googleSearch: {} }] });
      const geminiResult = await processGeminiResponse(geminiResponseText);
      newLearnings = geminiResult.learnings;
      newSourcedLearnings = geminiResult.sourcedLearnings;
      newUrls = geminiResult.urls;

      if (newUrls.some(url => visitedUrls.includes(url))) {
        output.log(`Some URLs already visited for query: ${serpQuery.query}, deduplicating.`);
        const dedupedUrls = newUrls.filter(url => !visitedUrls.includes(url));
        newUrls = dedupedUrls;
      }

      try {
        output.log(`Firecrawl scraping for query: ${serpQuery.query}...`);
        // Firecrawl disabled in Gemini-only mode
        const result = { data: [] };
        // Add type assertion to result to ensure TypeScript knows the structure
        const firecrawlResult = result as { data?: Array<{ url?: string }> };
        if (!firecrawlResult || !firecrawlResult.data) {
          output.log(`Invalid Firecrawl result for query: ${serpQuery.query}`);
          return {
            analysis: '',
            content: '',
            sources: [],
            methodology: '',
            limitations: '',
            citations: [],
            learnings: [],
            sourcedLearnings: [],
            visitedUrls: [],
            firecrawlResults: { metadata: {} } as SearchResponse
          };
        }

        // Collect URLs from this search, using optional chaining for safety
        const firecrawlUrls = compact(firecrawlResult.data.map(item => item.url));
        newUrls = [...newUrls, ...firecrawlUrls];
        const newBreadth = Math.ceil(breadth / 2);
        const newDepth = depth - 1;

        output.log("Researching deeper...");
        // Skip Firecrawl processSerpResult since Firecrawl is disabled (result.data is always empty)
        // Merge any existing learnings
        const allLearnings = [...learnings, ...newLearnings];
        const allUrls = [...visitedUrls, ...newUrls];

        if (newDepth > 0) {
          output.log(
            `Researching deeper, breadth: ${newBreadth}, depth: ${newDepth}`,
          );

          progress = {
            currentDepth: newDepth,
            currentBreadth: newBreadth,
            completedQueries: progress.completedQueries,
            currentQuery: serpQuery.query,
            totalDepth: progress.totalDepth,
            totalBreadth: progress.totalBreadth,
            totalQueries: progress.totalQueries,
          };

          if (onProgress) {
            onProgress(progress);
          }
          // Structured local progress log as well
          logResearchProgress(progress);

          // Enhanced Query Refinement
          // const keywords = extractKeywords(query + " " + learnings.join(" ")); // Keyword extraction and query expansion functions are not defined in the provided code.
          // const refinedQuery = expandQuery(serpQuery.researchGoal, keywords);
          // const nextQuery = refinedQuery; // Using original query for now as refinement is not implemented
          const nextQuery = serpQuery.query; // Using original query for now as refinement is not implemented
          const deeper = await deepResearch({
            query: nextQuery,
            breadth: newBreadth,
            depth: newDepth,
            learnings: allLearnings,
            visitedUrls: allUrls,
            onProgress,
            reportProgress,
            initialQuery,
            researchGoal,
          });
          return {
            analysis: deeper.analysis,
            content: deeper.content,
            sources: deeper.sources,
            methodology: deeper.methodology,
            limitations: deeper.limitations,
            citations: deeper.citations.map(c => c.reference),
            learnings: [...newLearnings, ...deeper.learnings],
            sourcedLearnings: [...newSourcedLearnings, ...(deeper.sourcedLearnings ?? [])],
            visitedUrls: [...newUrls, ...deeper.visitedUrls],
            firecrawlResults: deeper.firecrawlResults,
          };
        } else {
          output.log("Reached maximum research depth.");
          return {
            analysis: geminiResult.analysis || 'No analysis available',
            content: newLearnings.join('\n\n'),
            sources: [],
            methodology: 'Semantic chunking with Gemini Flash 2.5',
            limitations: 'Current implementation focuses on text analysis only',
            citations: [],
            learnings: newLearnings,
            sourcedLearnings: newSourcedLearnings,
            visitedUrls: newUrls,
            firecrawlResults: { metadata: { success: false, error: 'No metadata' }, ...result } as unknown as SearchResponse,
          };
        }
      } catch (error) {
        const errMsg = error instanceof Error ? error.message : String(error);
        if (isRateLimitError(error)) {
          output.log(`Rate limit exceeded processing query "${serpQuery.query}"`, { detail: rateLimitSummary(error) });
        } else {
          output.log(`Error processing query ${serpQuery.query}: ${errMsg}`);
        }
        return {
          analysis: '',
          content: '',
          sources: [],
          methodology: '',
          limitations: '',
          citations: [],
          learnings: [],
          sourcedLearnings: [],
          visitedUrls: [],
          firecrawlResults: { metadata: {} } as SearchResponse,
          errors: isRateLimitError(error)
            ? [`Rate limit exceeded (query: "${serpQuery.query}"): ${rateLimitSummary(error)}`]
            : [`Error: ${errMsg.substring(0, 150)}`],
        };
      } finally {
        progress.completedQueries += 1; // Increment completed queries count
        if (reportProgress) {
          reportProgress(progress); // Report progress after each query
        }
      }
    } catch (error) {
      const errMsg = error instanceof Error ? error.message : String(error);
      if (isRateLimitError(error)) {
        output.log(`Rate limit exceeded for query "${serpQuery.query}"`, { detail: rateLimitSummary(error) });
      } else {
        output.log(`Unhandled error for query "${serpQuery.query}": ${errMsg}`);
      }
      return {
        analysis: '',
        content: '',
        sources: [],
        methodology: '',
        limitations: '',
        citations: [],
        learnings: [],
        sourcedLearnings: [],
        visitedUrls: [],
        firecrawlResults: { metadata: {} } as SearchResponse,
        errors: isRateLimitError(error)
          ? [`Rate limit exceeded (query: "${serpQuery.query}"): ${rateLimitSummary(error)}`]
          : [`Error: ${errMsg.substring(0, 150)}`],
      };
    }
  };

  const promises = serpQueries.map((serpQuery) => limit(() => limitedProcessResult(serpQuery)));

  const results = await Promise.all(promises);

  visitedUrls = compact(results.flatMap((result: ProcessResult) => result?.visitedUrls));
  learnings = compact(results.flatMap((result: ProcessResult) => result?.learnings));
  const sourcedLearnings: SourcedLearning[] = results.flatMap((result: ProcessResult) => result?.sourcedLearnings ?? []);
  const collectedErrors = compact(results.flatMap((result: ProcessResult) => (result as ProcessResult & { errors?: string[] })?.errors ?? []));

  const processedData = {
    analysis: '',
    content: learnings.join('\n\n'),
    sources: [],
    methodology: 'Semantic chunking with Gemini Flash 2.5',
    limitations: 'Current implementation focuses on text analysis only',
    citations: [],
    learnings: learnings,
    sourcedLearnings: sourcedLearnings,
    visitedUrls: visitedUrls,
    firecrawlResults: { metadata: { success: false, error: 'Firecrawl disabled' }, data: [] } as SearchResponse,
  };

  // Firecrawl disabled in Gemini-only mode
  const firecrawlResponse = { data: [], metadata: { success: false, error: 'Firecrawl disabled' } } as SearchResponse;

  return {
    ...processedData,
    firecrawlResults: firecrawlResponse,
    errors: collectedErrors.length > 0 ? collectedErrors : undefined,
  };
}

interface WriteFinalReportParams {
  prompt: string;
  learnings: string[];
  sourcedLearnings?: SourcedLearning[];
  visitedUrls: string[];
  language?: string;
}

export async function writeFinalReport({
  prompt,
  learnings,
  sourcedLearnings,
  visitedUrls,
  language,
}: WriteFinalReportParams): Promise<string> {
  const langInstruction = language ? `\n\n**IMPORTANT: Write the ENTIRE report in ${language}. All headings, body text, analysis, and summaries must be in ${language}.**\n` : '';
  // 1. Create cache key
  let cacheKey: string;
  try {
    const keyObject: Record<string, unknown> = { prompt };
    const learningsHash = learnings.length > 0 ? String(learnings.reduce((acc, val) => acc + val.charCodeAt(0), 0)) : ''; // Hash learnings
    keyObject.learningsHash = learningsHash;
    const visitedUrlsHash = visitedUrls.length > 0 ? String(visitedUrls.reduce((acc, val) => acc + val.charCodeAt(0), 0)) : ''; // Hash visitedUrls (optional)
    keyObject.visitedUrlsHash = visitedUrlsHash; // Include visitedUrls hash in key (optional)
    cacheKey = JSON.stringify(keyObject);
  } catch (keyError) {
    output.log("Error creating report cache key:", { error: keyError instanceof Error ? keyError.message : 'Unknown error' });
    cacheKey = 'default-report-key'; // Fallback key
  }

  // 2. Check cache
  try {
    const cachedReport = reportCache.get(cacheKey);
    if (cachedReport) {
      output.log(`Returning cached report for key: ${cacheKey}`);
      return cachedReport.__returned;
    }
  } catch (cacheGetError) {
    output.log("Error getting report from cache:", { error: cacheGetError instanceof Error ? cacheGetError.message : 'Unknown error' });
    // Continue without cache if error
  }

  output.log("Generating outline...");
  const outlinePrompt = language ? `${prompt}${langInstruction}` : prompt;
  const outline = await generateOutline(outlinePrompt, learnings);
  output.log("Outline generated:", { outline });

  output.log("Writing report from outline...");
  const reportLearnings = language
    ? [`**Language instruction: Write entirely in ${language}.**`, ...learnings]
    : learnings;
  const { body: report, bibliography } = await writeReportFromOutline(outline, reportLearnings, visitedUrls, sourcedLearnings);
  output.log("Report generated.");

  output.log("Generating summary...");
  const summaryLearnings = language
    ? [`**Write this summary in ${language}.**`, ...learnings]
    : learnings;
  const summary = await generateSummary(summaryLearnings);
  output.log("Summary generated.");

  output.log("Generating title...");
  const title = await generateTitle(prompt, learnings);
  output.log("Title generated:", { title });

  const finalReport = `
# ${title}

## Abstract
${summary}

## Table of Contents
${outline}

${report}

## References
${bibliography.map(ref => `${ref}`).join('\n')}
`;

  // Return the full report without truncation — callers handle file output
  const finalReportContent = finalReport;

  output.log("Final Research Report generated", { length: finalReportContent.length });

  // 3. Store report in cache
  try {
    reportCache.set(cacheKey, {
      __returned: finalReportContent,
      __abortController: new AbortController(),
      __staleWhileFetching: undefined
    });
    output.log(`Cached report for key: ${cacheKey}`);
  } catch (cacheSetError) {
    output.log("Error setting report to cache:", { error: cacheSetError instanceof Error ? cacheSetError.message : 'Unknown error' });
  }

  // Note: file output is handled by the caller (mcp-server.ts or run.ts)
  // to allow configurable output directories.

  return finalReportContent;
}

export async function research(options: ResearchOptions): Promise<ResearchResult> {
  output.log(`Starting research for query: ${options.query}`);
  const researchResult = await deepResearch({
    query: options.query,
    depth: options.depth,
    breadth: options.breadth,
    learnings: options.existingLearnings || [],
    onProgress: options.onProgress,
  });
  output.log(`Deep research completed. Learnings: ${researchResult.learnings.length}, URLs: ${researchResult.visitedUrls.length}`);

  return researchResult;
}

export interface ResearchOptions {
    query: string;
    depth: number;
    breadth: number;
    existingLearnings?: string[];
    onProgress?: (progress: ResearchProgress) => void;
}

interface GeminiItem {
  learning?: string;
  learnings?: string[];
  url?: string;
}
interface GeminiResponse {
  items: GeminiItem[];
}

interface ProcessedGeminiResponse {
    analysis: string;
    learnings: string[];
    sourcedLearnings: SourcedLearning[];
    urls: string[];
    citations: { reference: string; context: string }[];
}


async function processGeminiResponse(geminiResponseText: string): Promise<ProcessedGeminiResponse> {
  // Try direct parse first, then fall back to JSON extraction from mixed text
  let responseData = safeParseJSON<GeminiResponse>(geminiResponseText, { items: [] });
  if (!responseData.items || responseData.items.length === 0) {
    const extracted = extractJsonFromText(geminiResponseText);
    if (extracted) {
      // Handle both { items: [...] } and raw array [...] formats
      if (Array.isArray(extracted)) {
        responseData = { items: extracted };
      } else if (extracted.items && Array.isArray(extracted.items)) {
        responseData = extracted as GeminiResponse;
      } else {
        // Single object response — wrap it
        responseData = { items: [extracted] };
      }
    }
  }

  const learnings: string[] = [];
  const sourcedLearnings: SourcedLearning[] = [];
  const urls: string[] = [];
  let sanitizedLearnings: string[] | undefined;
  if (Array.isArray(responseData.items)) {
    responseData.items.forEach(item => {
      const itemUrl = (item?.url && typeof item.url === 'string') ? item.url.trim() : '';

      // Add strict filtering for final research content
      if (item?.learning && typeof item.learning === 'string' &&
          !item.learning.includes('INTERNAL PROCESS:') &&
          !item.learning.startsWith('OUTLINE:') &&
          !item.learning.match(/^Step \d+:/)) {
        const text = item.learning.trim();
        learnings.push(text);
        if (itemUrl) sourcedLearnings.push({ text, sourceUrl: itemUrl });
      }
      if (item?.learnings && item.learnings.length > 0) {
        learnings.push(...item.learnings);
        if (itemUrl) {
          for (const l of item.learnings) {
            sourcedLearnings.push({ text: l, sourceUrl: itemUrl });
          }
        }
      }
      // Keep URL extraction as-is
      if (itemUrl) {
        urls.push(itemUrl);
      }
    });

    // Add final sanitization before return
    sanitizedLearnings = learnings.map(l => l.replace(/\[.*?\]/g, '').trim()).filter(l => l.length > 0);
  }



  // Extract citations from response text
  const citationMatches = geminiResponseText.match(/\[\[\d+\]\]/g) || [];
  const citations = citationMatches.map(match => ({
    reference: match,
    context: geminiResponseText.split(match)[1]?.split('.')[0] || '' // Get first sentence after citation
  }));
  return {
    analysis: '',
    learnings: (sanitizedLearnings ?? learnings).slice(0, 10),
    sourcedLearnings,
    urls: Array.from(new Set(urls)),
    citations
  };
}

export function validateAcademicInput(input: string): boolean {
  return input.length > 10 && input.trim().split(/\s+/).length >= 3;
}

export function validateAcademicOutput(text: string): boolean {
  const citationDensity = (text.match(/\[\[\d+\]\]/g) || []).length / (text.split(/\s+/).length / 100);
  const recentSources = (text.match(/\[\[\d{4}\]\]/g) || [])
    .filter((yr: string) => Number.parseInt(yr.replace(/[^\d]/g, ''), 10) > 2019).length;
  const conflictDisclosures = text.includes('Conflict Disclosure:') ? 1 : 0;
  return citationDensity > 1.5 && recentSources > 3 && conflictDisclosures === 1;
}

// Update conductResearch to use real sources
export async function conductResearch(
  query: string,
  depth: number = 3
): Promise<ResearchResult> {
  const splitter = new SemanticTextSplitter();
  const chunks = await splitter.splitText(query);
  // Use depth to limit how many chunks we process in this pass
  const limitedChunks = chunks.slice(0, Math.max(1, depth));
  // Batch model calls for all chunks
  const prompts = limitedChunks.map((chunk: string) => ({
    contents: [{ role: 'user', parts: [{ text: chunk }] }]
  }));
  const batch = await generateBatch(prompts);
  const results = await Promise.all(batch.map(b => b.response.text()));
  // Firecrawl disabled in Gemini-only mode
  const firecrawlResponse = { data: [], metadata: { success: false, error: 'Firecrawl disabled' } } as SearchResponse;
  return {
    content: results.join('\n\n'),
    sources: [],
    methodology: 'Semantic chunking with Gemini Flash 2.0',
    limitations: 'Current implementation focuses on text analysis only',
    citations: results.flatMap((r: string) =>
      (r.match(/\[\[\d+\]\]/g) || []).map((ref: string) => ({ reference: ref }))
    ), // Extract citations from content
    learnings: [],
    sourcedLearnings: [],
    visitedUrls: [],
    firecrawlResults: firecrawlResponse,
    analysis: ''
  };
}

// Create proper empty ResearchResult objects
const createEmptyResearchResult = (): ResearchResult => ({
  content: '',
  sources: [],
  methodology: '',
  limitations: '',
  citations: [],
  learnings: [],
  sourcedLearnings: [],
  visitedUrls: [],
  firecrawlResults: { metadata: {} } as SearchResponse,
  analysis: ''
});

// Add type-safe firecrawl result handling
interface FirecrawlResult {
  url?: string;
  markdown?: string | Promise<string>;
}

// Update the SearchResponse interface to include metadata
interface SearchResponse {
  data: FirecrawlResult[];
  metadata: { success: boolean; error: string }; // Add metadata property
}

// Type guard helpers
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null;

// Then use in processFirecrawlData:
const processFirecrawlData = (result: unknown): SearchResponse => {
  const dataRaw = isObject(result) && Array.isArray(result.data) ? (result.data as unknown[]) : [];
  const data = dataRaw.filter((item: unknown): item is FirecrawlResult => isObject(item) && typeof item.url === 'string');
  const metadata = isObject(result) && isObject(result.metadata)
    ? (result.metadata as { success?: unknown; error?: unknown })
    : {};
  const success = typeof (metadata.success) === 'boolean' ? metadata.success : false;
  const error = typeof (metadata.error) === 'string' ? metadata.error : 'No metadata';
  return { data, metadata: { success, error } };
};