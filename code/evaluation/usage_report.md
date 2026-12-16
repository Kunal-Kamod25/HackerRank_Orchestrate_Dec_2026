# Token Usage and Cost Analysis

- **Requests processed:** 500
- **Total runtime:** 4472.70s (8.95s / request)
- **Provider:** Ollama (local GPU inference)
- **Primary agent model:** `qwen2.5:3b`
- **Vision-Language model (media indexing):** `moondream`

## Per-Model Breakdown (Scored Agent Run)

| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ollama (local) | `qwen2.5:3b` | 878 | 1,311,775 | 231,488 | 1,543,263 | \$0.0000 |
| Ollama (local VLM pre-index) | `moondream` | 80 | 63,651 | 7,112 | 70,763 | \$0.0000 |

## Overall Totals

- **Total model calls:** 958
- **Total input tokens:** 1,375,426
- **Total output tokens:** 238,600
- **Total tokens:** 1,614,026
- **Average tokens per request:** 3,228.1
- **Estimated total cost:** \$0.0000
- **Estimated cost per request:** \$0.000000
