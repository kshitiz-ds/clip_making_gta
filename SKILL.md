---
name: atrangi-clipper
description: Extract 15-45s Hinglish YouTube Shorts (9:16) and 5-10m English highlight clips (16:9) from public YouTube gaming videos without downloading the full source file.
---

# Atrangi Gaming Clipper Skill

## When to Use
Use this skill whenever the user provides a public YouTube gameplay URL (GTA 6, NFS Most Wanted, etc.) and asks to find highlights, generate Hinglish Shorts metadata, English long-clip metadata, or export clips locally.

## Workflow
1. Always inspect the requested game profile under `profiles/<game>.md` first.
2. Run an analysis pass first so the user can verify timestamps before rendering:
   ```bash
   uv run python clipper.py "<YOUTUBE_URL>" --game gta6 --analyze-only
