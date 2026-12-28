#!/usr/bin/env node
/**
 * JSON-over-stdin/stdout bridge for the real npm `webxtract` package.
 *
 * Request:  { "html": string, "url"?: string|null, "formats"?: string[] }
 * Response: { "ok": true, "latency_ms": number, "result": object, "model_version": string }
 *        or { "ok": false, "error": { "code": string, "message": string }, "latency_ms"?: number }
 */
import { extract, modelVersion, ExtractError } from "webxtract";
import { createInterface } from "node:readline";

const ALLOWED_FORMATS = new Set(["text", "markdown", "html"]);

function fail(code, message, latencyMs = null) {
  const payload = { ok: false, error: { code, message } };
  if (latencyMs !== null) {
    payload.latency_ms = latencyMs;
  }
  process.stdout.write(JSON.stringify(payload) + "\n");
  process.exit(1);
}

function readStdin() {
  return new Promise((resolve, reject) => {
    const chunks = [];
    const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
    rl.on("line", (line) => chunks.push(line));
    rl.on("close", () => resolve(chunks.join("\n")));
    rl.on("error", reject);
  });
}

function normalizeFormats(formats) {
  if (formats == null) {
    return ["text", "markdown", "html"];
  }
  if (!Array.isArray(formats) || formats.length === 0) {
    throw new Error("formats must be a nonempty array of text|markdown|html");
  }
  const unique = [];
  for (const item of formats) {
    if (typeof item !== "string" || !ALLOWED_FORMATS.has(item)) {
      throw new Error(`unsupported format: ${String(item)}`);
    }
    if (!unique.includes(item)) {
      unique.push(item);
    }
  }
  return unique;
}

async function main() {
  let raw;
  try {
    raw = await readStdin();
  } catch (err) {
    fail("stdin_error", err instanceof Error ? err.message : String(err));
    return;
  }

  let request;
  try {
    request = JSON.parse(raw);
  } catch (err) {
    fail("invalid_json", err instanceof Error ? err.message : String(err));
    return;
  }

  if (!request || typeof request !== "object" || Array.isArray(request)) {
    fail("invalid_request", "request must be a JSON object");
    return;
  }

  const html = request.html;
  if (typeof html !== "string" || html.trim().length === 0) {
    fail("invalid_html", "html must be a nonempty string");
    return;
  }

  let formats;
  try {
    formats = normalizeFormats(request.formats);
  } catch (err) {
    fail("invalid_formats", err instanceof Error ? err.message : String(err));
    return;
  }

  const url =
    typeof request.url === "string" && request.url.trim().length > 0
      ? request.url.trim()
      : null;

  const started = performance.now();
  try {
    const result = await extract(html, { url, formats });
    const latencyMs = Math.round((performance.now() - started) * 1000) / 1000;
    process.stdout.write(
      JSON.stringify({
        ok: true,
        latency_ms: latencyMs,
        model_version: modelVersion,
        result,
      }) + "\n",
    );
  } catch (err) {
    const latencyMs = Math.round((performance.now() - started) * 1000) / 1000;
    if (err instanceof ExtractError) {
      fail(err.code || "extract_error", err.message, latencyMs);
      return;
    }
    fail("extract_error", err instanceof Error ? err.message : String(err), latencyMs);
  }
}

main();
