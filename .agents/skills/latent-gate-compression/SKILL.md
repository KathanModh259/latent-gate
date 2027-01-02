---
name: latent-gate-compression
description: |
  Shrink logs, long text, RAG documents and images locally before spending LLM
  tokens on them. Use when you need to understand (not edit) a large log, JSON
  dump or document, when several retrieved documents must be read, or when the
  user asks to save tokens. Text works offline; images need Ollama.
version: 2.0.0
author: Kathan Modh
license: Proprietary (see LICENSE)
---

# LatentGate compression

Prefer the `latent-gate` MCP tools (`read_file_optimized`, `optimize_text`) when they are
available. These scripts are the fallback for agents without MCP.

## Scripts

All are in `.agents/skills/latent-gate-compression/scripts/` and print JSON with a
`compact_payload`. Reason over that instead of the original.

```bash
python compress_text.py <file_or_text> [auto|compress|summarize|condense|code]
python compress_docs.py "<question>" <doc1> <doc2> ...
python compress_image.py <image_path> ["question"]     # needs Ollama
```

Text and documents go through an offline optimizer. If Ollama is running, a local model's
shorter version is used only when it keeps every number, identifier, URL and code block.

## When not to use it

- Files you are about to edit: read them directly.
- Short inputs (under about 500 tokens): there is little to save.
- Images where exact text or pixels matter: the payload is a small model's description.

Savings depend on the content. Repetitive logs shrink the most, ordinary prose the least.
Tell the user when you worked from a compressed version.

## Setup

```bash
pip install "latent-gate[tokens]"
ollama pull llava:7b        # images only
ollama pull phi3:mini       # optional, for text
```

To use other models, set `LATENTGATE_VISION_MODEL`, `LATENTGATE_TEXT_FAST_MODEL` and
`LATENTGATE_TEXT_SMART_MODEL`.
