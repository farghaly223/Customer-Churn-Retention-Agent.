# Demo retention documents

Every file in this folder is **sample/demo data** written for the university
project. These are not real telecom company policies, offers, or legal terms.

The files use a small front-matter block:

```text
---
title: Example title
doc_type: policy
demo_data: true
---
```

`src/tools/chroma_tool.py` loads only files named like `01_*.md`, `02_*.md`,
and so on. Build the vector index later with:

```bash
python -m scripts.build_chroma_index
```
