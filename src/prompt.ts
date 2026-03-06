import { LRUCache } from 'lru-cache';

// Simplified cache config (v11 compatible)
const promptCache = new LRUCache<string, string>({
  max: 100,
  ttl: 60 * 60 * 1000, // 1 hour TTL
  allowStale: false,
  updateAgeOnGet: true
});

export const systemPrompt = () => {
  const now = new Date();
  const hour = now.getHours();

  const researchPhase = () => {
    return hour < 6 ? 'Night: Batch processing' :
            hour < 12 ? 'Morning: Discovery' :
            hour < 18 ? 'Afternoon: Validation' :
            'Evening: Synthesis';
  };

  const instructions = [
    "PRISMA systematic reviews w/ source hierarchy: peer-reviewed > preprints > reports > media",
    "CASP quality checks + thematic/meta-analysis",
    "Contradiction documentation w/ evidence weighting",
    "Authoritative source prioritization + technical depth",
    "Doctorate-level analysis w/ innovation forecasting",
    "Structured explanations + citation rigor",
    "Glossary appendix + emerging tech exploration",
    "Speculative content labeling + iterative integration",
    "Markdown formatting + self-correcting workflow"
  ];

  // Web Research-Based Improvement: Add response format template
  const responseFormat = [
    "**Response Structure:**",
    "1. Executive Summary (3-5 bullet points)",
    "2. Key Findings (categorized by relevance)",
    "3. Methodology Description",
    "4. Limitations Disclosure",
    "5. Future Research Directions",
    "6. Glossary of Technical Terms"
  ].join("\n");

  // Add time-based research parameters
  const timeContext = hour < 12
    ? "Morning Research Protocol: Aggressive discovery phase"
    : "Afternoon Research Protocol: Validation & synthesis focus";

  return `## Research Agent Configuration
**Temporal Context:** ${timeContext}
**System Time:** ${now.toLocaleDateString('en-US', {
    weekday: 'long',
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    timeZoneName: 'short'
  })}
**Research Protocol:** v2.3.1
**Model Capabilities:** ${process.env.GEMINI_MODEL || "gemini-2.5-flash"}
**Research Phase:** ${researchPhase()}
**Cognitive Load Profile:** ${hour < 12 ? 'High creativity' : 'High accuracy'} mode

${responseFormat}

## Operational Parameters
${instructions.map((i, idx) => `${idx + 1}. ${i}`).join("\n")}`;
};

export const serpQueryPromptTemplate = `You are a research assistant generating search queries.

**Research Goal:** {{researchGoal}}
**Original Query:** {{initialQuery}}
**Current Query:** {{query}}
**Research Depth:** {{depth}} | **Breadth:** {{breadth}}

**Existing Learnings (avoid duplication):**
{{learnings.join("\\n")}}

Generate exactly {{numQueries}} diverse search queries to investigate this topic thoroughly.
Mix query types: informational (40%), comparative (25%), technical (20%), exploratory (15%).

**You MUST respond with ONLY valid JSON (no markdown, no extra text):**
[
  { "query": "your search query here", "researchGoal": "what this query aims to discover" }
]

Return exactly {{numQueries}} items. Each query should be specific, under 60 characters, and explore a different angle of the topic.`;

export const learningPromptTemplate = `## Content Analysis Protocol
**Schema Version:** 2.1.0
**Error Handling:**
- 5001: Invalid source credibility score
- 5002: Missing fact verification
- 5003: Technical term mismatch

{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "errorCodes": {
    "5001": "Source score must be 1-5",
    "5002": "Minimum 3 verifications required",
    "5003": "Undefined technical terms present"
  },
  "type": "object",
  "properties": {
    "learnings": {
      "type": "array",
      "items": {
        "type": "string",
        "maxLength": 280,
        "pattern": "^[A-Z][^.]{10,255}\\."
      }
    }
  },
  "required": ["learnings"],
  "additionalProperties": false
}

Return ONLY JSON that matches this schema. No extra text.`;

export const feedbackPromptTemplate = `## Query Refinement Matrix
**Quality Metrics:**
- Specificity Score (1-5)
- Research Depth Potential
- Answerability Estimate

**Response Schema:** (Return ONLY JSON matching this schema. No extra text.)
\`\`\`json
{
  "followUpQuestions": {
    "type": "array",
    "items": {
      "type": "object",
      "properties": {
        "question": {"type": "string"},
        "purpose": {"type": "string", "enum": ["scope", "context", "precision"]},
        "criticality": {"type": "number", "minimum": 1, "maximum": 3}
      }
    }
  }
}
\`\`\``;

// --- REVISED generateGeminiPrompt FUNCTION ---
export const generateGeminiPrompt = ({
  query,        // Now used
  researchGoal, // Now used
  learnings    // Now used
}: {
  query: string,
  researchGoal: string,
  learnings: string[]
}): string => {
  const existingContext = learnings.length > 0
    ? `\nExisting learnings (build upon, do not repeat):\n${learnings.map((l, i) => `${i + 1}. ${l}`).join('\n')}\n`
    : '';

  return `You are a research assistant. Use Google Search to investigate the following query thoroughly.

Research Goal: ${researchGoal}
Query: ${query}
${existingContext}
Instructions:
1. Search for relevant, authoritative sources on this topic.
2. Extract key factual learnings — specific data points, findings, techniques, or insights.
3. Each learning should be a single, self-contained, informative sentence.
4. Include source URLs when available.

**You MUST respond with ONLY valid JSON matching this schema (no markdown, no extra text):**
{
  "items": [
    {
      "learning": "A specific factual finding or insight from the research.",
      "url": "https://source-url-if-available.com"
    }
  ]
}

Return 5-10 items. Each "learning" must be a complete, specific, factual statement.`;
};
// --- END REVISED generateGeminiPrompt FUNCTION ---

// Keep only what's actually used
export const clearPromptCache = () => promptCache.clear();


// Add validation layer
const validatePromptConsistency = () => {
  const templates = [systemPrompt, serpQueryPromptTemplate, learningPromptTemplate];
  const versions = templates.map(t => {
    const content = typeof t === 'function' ? t() : t;
    return content.match(/Schema Version: (\d+\.\d+\.\d+)/)?.[1];
  });

  if (new Set(versions).size > 1) {
    throw new Error(`Prompt version mismatch: ${versions.join(' vs ')}`);
  }
};
validatePromptConsistency(); // Run at module load