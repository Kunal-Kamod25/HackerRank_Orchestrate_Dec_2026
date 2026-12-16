# Are the Campaigns Working? — Campaign Decision Agent & Evaluator

## Architecture Overview

This solution implements an evidence-grounded, multimodal campaign allocation agent and whole-agent evaluator in `code/`:

1. **Temporal & Scope-Aware Retrieval (`tools/db_tools.py`)**:
   - Reads the campaign brief (`dataset/campaign_briefs/`) and queries all 8 SQLite tables (`case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ads`, `ab_tests`, `video_segment_metrics`).
   - Strictly enforces the `as_of` cutoff across deliveries (`delivery_date <= as_of`), outcome and secondary reports (`reported_on <= as_of`, resolving to the latest report per delivery/event), active ad limits (`effective_on <= as_of AND reported_on <= as_of`), A/B tests (`reported_on <= as_of`), and video segment metrics (`reported_on <= as_of`).
   - Pools multi-delivery `(scope_id, ad_id)` pairs and A/B test arms across deliveries when appropriate.

2. **Multimodal Creative Inspection (`tools/media_tools.py` + `tools/extract_video_frames.ps1`)**:
   - Extracts timestamped keyframes from `.mp4` video ads (using Windows .NET `MediaPlayer` on Windows or `ffmpeg` on macOS/Linux) into labeled contact sheets, and inspects all 60 still images and 28 videos using Ollama's local Vision-Language Model (`moondream`).
   - Caches VLM visual summaries in `cache/media_index.json` (while supporting live on-demand VLM inspection when uncached).

3. **LLM Reasoning & Synthesis (`agent/campaign_agent.py`)**:
   - Uses `qwen2.5:3b` via Ollama with structured JSON output to interpret request-specific constraints (e.g., per-ad signed contribution terms, full-budget reservation alternatives, hold directives, and test pricing/timing notes), generate grounded creative edits/briefs, analyze completed A/B comparisons, design follow-up A/B tests, and write concise rationales.

4. **Deterministic Mathematical & Constraint Verifier (`agent/verifier.py`)**:
   - Computes exact `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` metrics (including pending/unavailable statuses and exact secondary limit checks).
   - Optimizes eligible allocations subject to total budget, scope spend caps, active ad limits, and secondary metric compliance.
   - Verifies budget reconciliation (`allocations + unallocated == budget_usd`), eligibility, caps, and source citation validity before emitting each row.

5. **Whole-Agent Evaluator (`evaluation/main.py`)**:
   - Audits every scored case across **Evidence** (cutoff, scope eligibility, citation validity), **Reasoning** (A/B coverage, creative/test grounding, and an LLM-as-judge semantic audit via `qwen2.5:3b`), and **Decision** (budget reconciliation, caps, secondary limit compliance).
   - Generates `evaluation/evaluation.md` (one verdict per `case_id`) and pairs with `evaluation/usage_report.md` (token & cost analysis).

## Setup Instructions

1. Ensure Python 3.12+ and [Ollama](https://ollama.com/) are installed.
2. Install Python dependencies:
   ```bash
   pip install -r code/requirements.txt
   ```
3. Start Ollama and pull the required local models:
   ```bash
   ollama serve
   ollama pull qwen2.5:3b
   ollama pull moondream
   ```
4. (Optional) Copy `code/.env.example` to `code/.env` to customize model names or `OLLAMA_HOST`.

## Reproduce Submission Outputs

Run from the repository root (`dataset/` must be present at the root):

```bash
# 1. Build VLM media index (skipped automatically if code/cache/media_index.json exists)
python3 code/tools/media_tools.py

# 2. Run the agent across all 500 scored requests -> writes ./output.csv, traces/, and evaluation/usage_report.md
python3 code/main.py

# 3. Run the whole-agent evaluator -> writes code/evaluation/evaluation.md
python3 code/evaluation/main.py
```

For quick validation on the 37 sample requests:

```bash
python3 code/main.py --sample
python3 code/evaluation/main.py --sample
```

## How Comparisons & Tests Work

- **Completed A/B tests (`status: "analyzed"`)**: Retrieved from `ab_tests.sqlite` up to `as_of`, pooling deliveries per arm and computing exact spend, qualifying outcomes, cost per outcome, and secondary metric pass/fail. The agent inspects `changed_element` and `held_fixed` to determine whether an effect is isolated or confounded across multiple changes.
- **Proposed tests (`status: "proposed"`)**: Designed when requested or when creative/video-segment/peer evidence indicates a promising test. Specifies `arms`, `varied`, `held_fixed`, and `decision_rule`, plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` whenever test prices or deadlines appear in the request or active `ad_limits` notes.

## Reproducibility, Cost, and Nondeterminism

- All inference runs locally via Ollama (`qwen2.5:3b` for agent/evaluator reasoning, `moondream` for VLM inspection) at **$0.00 API cost**.
- Low sampling temperatures (`0.1` for the agent, `0.0` for the evaluator) and deterministic mathematical/constraint verification minimize run-to-run variance, though minor wording differences in `rationale` or `creative_recommendations` can occur across local model runs.
