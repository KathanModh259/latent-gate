---
name: token-optimizer
description: Read large logs, JSON/API responses, data exports and long documents through LatentGate's token optimizer instead of reading them raw. Use when a file you only need to understand (not edit) is likely over ~2,000 tokens — log files, stack-trace dumps, pretty-printed JSON, CSV/NDJSON exports, long docs or RAG chunks — or when the user asks to save tokens/context.
---

# Token optimizer

The `latent-gate` MCP server returns a compact version of text with the
facts intact. It runs locally in ~1ms per file, needs no Ollama or API key,
and gives the same output for the same input.

## Use it for files you need to *understand*

Call `read_file_optimized` instead of reading the file directly when it is
large and you only need its content:

- **Logs**: lines that differ only in numbers are folded to an example plus counts and
  ranges (`id=5001…5398`), even when other messages sit between them. Typically ~80%
  smaller. Individual IDs are lost, so put any ID you care about in `question`.
- **Pretty-printed JSON**: minified losslessly (values and spellings untouched). ~30% smaller.
- **Long docs / RAG chunks**: pass `question` and `level: "aggressive"` or a
  `max_tokens` budget to keep only the sentences relevant to what you need.

Lines with different words, quoted errors or URLs are never folded together, and the
first line showing a rare value (one `status=500` among 200s) is kept.

Code blocks, URLs and quoted strings are always returned byte-for-byte. Source and config
files come back unchanged unless you use `aggressive` or `max_tokens`.

## Don't use it for files you will edit

The optimized text is not byte-identical to the file (JSON is minified, runs
are folded). Read files you intend to modify with the normal file-reading tool,
so your edits match the real content.

## Levels

| level | what it does | facts kept |
|-------|--------------|------------|
| `lossless` | trailing/blank-line whitespace, JSON minify, exact-duplicate folding | all |
| `balanced` (default) | + log-run folding, filler removal | all except folded log values (counts/ranges kept) |
| `aggressive` | + keeps the most relevant sentences (~50%) | most; the actual request is never dropped |

`optimize_text` does the same for text you already have, and `count_tokens`
measures size. Report the savings (`original_tokens` → `optimized_tokens`)
when it helps the user see what was saved.
