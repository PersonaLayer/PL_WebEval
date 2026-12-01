# PL_WebEval

PL_WebEval is the automated benchmarking tool of the [PersonaLayer](https://github.com/PersonaLayer) project. For each test case it opens a live website in headless Chromium (Playwright), captures the baseline page, asks a large language model to generate CSS and JavaScript adaptations for a selected UX persona, applies them, captures the adapted page, and records the model's self-assessed scores (accessibility, text readability, visual complexity) before and after adaptation.

## Installation

Requirements: Python 3.10+, Node.js 18+ (for the vendored Playwright MCP server), an [OpenRouter](https://openrouter.ai) API key.

```bash
pip install -e .
python setup_playwright.py          # installs Playwright and Chromium
cp .env.example .env                # then put your own key in .env (never commit it)
```

## Running an evaluation

```bash
python run_evaluation.py --testcases data/test_cases.csv --output results/my_run
```

Runs are resumable: progress is kept in `.test_state.json`, so running the same command again continues where it stopped.

### Test-case format

```csv
Website,Task Goal,Task Steps,Success Criteria,LLM,Gen LLM,Ux Profile,TestCaseID,Status
https://www.kurly.com,Evaluate homepage UX and accessibility,Load homepage; analyze baseline; apply UX adaptation; analyze adapted,Page loads and analysis completes,google/gemini-2.5-flash,google/gemini-2.5-flash,Low Vision,TC_00451,
```

`Ux Profile` must match a persona name in `data/ux_profiles.csv` (45 personas in 8 categories). `LLM` and `Gen LLM` are OpenRouter model identifiers.

## Output

Each run folder contains `overall_results.csv` (one row per test case), summary tables (`overall_model_stats.csv`, `overall_profile_stats.csv`, `overall_run_stats.csv`), an HTML report, and one sub-folder per test case with the baseline and adapted screenshots and page snapshots.

## Scripts

`scripts/` holds the analysis scripts used in the PersonaLayer study: combining runs (`combine_comprehensive.py`, `create_overall_results_csv.py`), statistics (`analyze_results.py`, `generate_stats_from_overall.py`), side-by-side screenshots for the expert evaluation (`comparativescreenshot.py`, `combine_screenshots.py`), and the Google Apps Script that built the blinded expert rating form (`generate_google_form_script.py`, `google_form_script.js`).

## Study data

The benchmark data of the PersonaLayer study are available from the authors on reasonable request.

The scores produced by this tool are self-assessments by the evaluated model. They should be used as signals for human review, not as independent accessibility measurements.

## Citation

```bibtex
@phdthesis{aksu2026dissertation,
  author = {Aksu, Emirhan},
  title  = {The Use of Artificial Intelligence in Web Interface Evaluation and Adaptation for Personalized Web Experiences},
  school = {Hanyang University},
  year   = {2026}
}
```

## License

Apache License 2.0 (see `LICENSE`). The vendored Playwright MCP server in `src/pl_webeval/playwright-mcp-main/` keeps its own license (see `docs/VENDORING.md`).
