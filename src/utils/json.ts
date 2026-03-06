export function extractJsonFromText(text: string): any | null {
  if (!text) {
    return null;
  }
  try {
    // Strip markdown code fences first
    const stripped = text.replace(/```(?:json)?\s*\n?/gi, '').replace(/```\s*$/gm, '').trim();

    // Try direct parse first (handles clean JSON responses)
    try {
      return JSON.parse(stripped);
    } catch { /* fall through to bracket matching */ }

    // Find JSON using bracket matching (handles nested objects/arrays)
    const starts = ['{', '['];
    const ends: Record<string, string> = { '{': '}', '[': ']' };
    for (const startChar of starts) {
      const startIdx = stripped.indexOf(startChar);
      if (startIdx === -1) continue;

      let depth = 0;
      let inString = false;
      let escape = false;
      for (let i = startIdx; i < stripped.length; i++) {
        const ch = stripped[i];
        if (escape) { escape = false; continue; }
        if (ch === '\\') { escape = true; continue; }
        if (ch === '"') { inString = !inString; continue; }
        if (inString) continue;
        if (ch === startChar) depth++;
        else if (ch === ends[startChar]) {
          depth--;
          if (depth === 0) {
            const candidate = stripped.substring(startIdx, i + 1);
            try {
              return JSON.parse(candidate);
            } catch {
              break; // try next start character
            }
          }
        }
      }
    }

    console.warn("No valid JSON found in text.");
    return null;
  } catch (error) {
    console.error("Error during JSON extraction:", error);
    return null;
  }
}

export function isValidJSON(jsonString: string): boolean {
  try {
    JSON.parse(jsonString);
    return true; // Parsing succeeded, it's valid JSON
  } catch {
    return false; // Parsing failed, it's not valid JSON
  }
}

export function safeParseJSON<T>(jsonString: string, defaultValue: T): T {
  try {
    return JSON.parse(jsonString) as T; // Attempt to parse and cast to type T
  } catch {
    return defaultValue; // Return defaultValue if parsing fails
  }
}

export function stringifyJSON(jsonObject: any, prettyPrint: boolean = false): string | null {
  try {
    if (prettyPrint) {
      return JSON.stringify(jsonObject, null, 2); // Pretty print with indentation of 2 spaces
    } else {
      return JSON.stringify(jsonObject);
    }
  } catch {
    return null; // Return null if stringification fails
  }
}
