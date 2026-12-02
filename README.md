# PL_WebEval

PL_WebEval is the automated benchmarking tool of the [PersonaLayer](https://github.com/PersonaLayer) project. For each test case it opens a live website in a headless browser through a bundled Playwright MCP server and captures the page. It then asks a large language model to write CSS and JavaScript that adapt the page for a selected UX persona, applies that code and captures the page again. A model scores both versions (accessibility, text readability, visual complexity) and compares the two screenshots.

Project website: [personalayer.org](https://personalayer.org/)

## Requirements

- Python 3.10 or later
- Node.js 18 or later, with npm
- Microsoft Edge, the default browser, or another browser chosen with `PLAYWRIGHT_BROWSER` (see Configuration)
- An [OpenRouter](https://openrouter.ai) API key

## Installation

Run these commands from the repository root, ideally inside a virtual environment.

```bash
git clone https://github.com/PersonaLayer/PL_WebEval.git
cd PL_WebEval
pip install -e .          # the package, with httpx and python-dotenv
pip install mcp           # Python MCP client, required but not installed by the line above
pl-webeval-setup-mcp      # builds the bundled MCP server and installs Playwright's Chromium
cp .env.example .env      # then replace YOUR_OPENROUTER_KEY in .env with your key
```

`pip install -e .` installs only `httpx` and `python-dotenv`. The `mcp` package is what `evaluator.py` uses to talk to the browser server, but it is not listed as a dependency, so it has to be installed separately. Without it no browser session starts.

`pl-webeval-setup-mcp` (the same as `python -m pl_webeval.setup_mcp`) runs `npm ci`, `npm run build` and `npx playwright install chromium` in `src/pl_webeval/playwright-mcp-main/`. The build step is required, because the server's `cli.js` loads compiled files from `lib/`. On macOS and Linux it also runs `npx playwright install-deps`, which on Linux installs system packages and may ask for your password.

Do not use `setup_playwright.py` from the repository root. It is left over from an earlier layout, installs a different MCP server (`@upstash/playwright-mcp-server`) and writes its settings to a path that does not exist in this repository.

`.env` is listed in `.gitignore`, so your key stays out of version control.

## Configuration

PL_WebEval reads these variables from the environment or from `.env` in the repository root.

| Variable | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | none | Required. It can also be passed with `--api-key`. |
| `PLAYWRIGHT_BROWSER` | `msedge` | Browser that the MCP server starts. `chromium` uses the Chromium installed by `pl-webeval-setup-mcp`. Other accepted values include `chrome`, `firefox` and `webkit`. The browser must be installed. |
| `PLAYWRIGHT_HEADLESS` | `true` | Set to `false` to watch the browser. |
| `PLAYWRIGHT_FULLPAGE` | `true` | Set to `false` to capture only the viewport. |
| `PLAYWRIGHT_MCP_CLI_PATH` | bundled server | Path to a different Playwright MCP `cli.js`. |

The `TESTCASES_CSV`, `OUTPUT_ROOT` and `MODEL_ALIAS_JSON` entries in `.env.example` are not read by the code.

## Running an evaluation

```bash
python run_evaluation.py --testcases data/test_cases.csv --output results/my_run
```

`python -m pl_webeval.cli` accepts the same options. The `pl-webeval` and `pl-webeval-healthcheck` commands that pip creates from `pyproject.toml` do not work in this version.

| Option | Meaning |
|---|---|
| `--testcases FILE` | Test-case CSV. Always give it, because the default file (`data/test_cases_default.csv`) is not included. |
| `--output DIR` | Run folder. Without it, a new `results/run_<timestamp>` folder is created in the repository. |
| `--api-key KEY` | OpenRouter key, instead of `OPENROUTER_API_KEY`. |
| `--no-resume` | Ignore saved progress and run every test case again. |
| `--analyze-only DIR` | Only rebuild `analysis_output/` for an existing run folder. This needs the optional packages listed under Output. |

`data/test_cases.csv` is a small example: three test cases on `https://example.com`, the Low Vision persona with each of the three models used in the study. Each test makes several model calls with screenshots, so keep runs small. `python scripts/generate_test_csvs.py` writes `data/smoketest_sites.csv` (one test case per website) and `data/test_cases_full_suite.csv` (every persona with every model, 135 test cases per website) for the websites listed at the top of the script, by default only `https://example.com`.

```bash
python scripts/generate_test_csvs.py
python run_evaluation.py --testcases data/smoketest_sites.csv --output results/smoke
```

Progress is saved in `.test_state.json` inside the run folder. Running the same command again skips completed test cases and retries failed ones. If the websites, personas or models in the test-case file change, the saved progress is discarded and the run starts over.

If every test ends with status `blocked` and the error `No browser session (Playwright MCP is not connected); the page was not opened`, no browser session was started. Check that `mcp` is installed and that `pl-webeval-setup-mcp` finished without errors. If the output says that a browser is not found or not installed, install it or change `PLAYWRIGHT_BROWSER`.

### Browser session and bot checks

PL_WebEval opens each page in a standard browser session started by the bundled Playwright MCP server, with the browser's own user agent and default headers. It does not change the user agent, add headers or run scripts to hide automation. One upstream setting remains: like Playwright MCP 0.0.26, the bundled server starts Chromium-based browsers, including the default Edge, in Playwright's assistant mode, in which `navigator.webdriver` is `false` (see `src/pl_webeval/playwright-mcp-main/src/config.ts`). This setting has not changed since the server was added in September 2025.

The model in the `LLM` column classifies each loaded page. If it classifies the page as a bot check, such as a CAPTCHA, a "checking your browser" page or an access-denied page, with a confidence above 0.7, or does so on a second classification when the page text contains typical bot-check phrases, the test is marked `blocked` with an error message that says so and is skipped: nothing is scored or adapted, and the run moves on to the next test case. A screenshot and snapshot of the page are kept in the test's folder, and later test cases for that website in the same run are recorded as `blocked` without loading the page again. Pages that cannot be reached because of a network or DNS error are also marked `blocked`. Any other page is evaluated normally, also when the model cannot classify it.

Only test websites that you own or whose terms of use allow automated access, and keep runs small.

### Test-case format

```csv
Website,Task Goal,Task Steps,Success Criteria,LLM,Gen LLM,Ux Profile,TestCaseID,Status
https://example.com,Evaluate homepage UX and accessibility,Load homepage; analyze baseline; apply UX adaptation; analyze adapted,Page loads and analysis completes,google/gemini-2.5-flash,google/gemini-2.5-flash,Low Vision,TC_00002,
```

- `Website` is the page that is opened.
- `Gen LLM` is the OpenRouter model that writes the adaptation. `LLM` is the model that checks whether the page is a bot check, scores the pages and compares the screenshots. If `Gen LLM` is empty, `LLM` does both.
- `Ux Profile` must match a `Profile Name` in `data/ux_profiles.csv`, which lists the 45 personas. If it does not match, the page is scored but not adapted.
- `TestCaseID` becomes part of the test's output folder name.
- `Task Goal`, `Task Steps`, `Success Criteria` and `Status` are not used by the evaluation.

## Output

```
results/my_run/
  .test_state.json                   progress, used to resume
  website_https_example_com/         one folder per website
    example.com_TC_00002/            one folder per test case
      baseline_screenshot.png
      baseline_snapshot.html
      adapted_screenshot_Low_Vision.png
      adapted_snapshot_Low_Vision.html
      comprehensive_analysis.json    scores, generated code, models and token counts
      test_info.txt
  statistical_analysis/              aggregated_results.csv, persona_summary.csv, results_summary.md
```

When a run finishes, PL_WebEval also writes an HTML dashboard (`index.html`) and the tables `overall_run_stats.csv`, `overall_model_stats.csv` and `overall_profile_stats.csv` into the first website's folder. Charts in `statistical_analysis/` are drawn when `matplotlib` is installed, and an `analysis_output/` folder with figures, tables and `dashboard.html` is created when `pandas`, `numpy`, `matplotlib` and `seaborn` are installed. Pillow, if installed, compresses large screenshots before they are sent to the model and is needed by the screenshot scripts.

```bash
pip install matplotlib pandas numpy seaborn pillow   # optional
```

To merge the per-test files of one website folder into `overall_results.json` and `overall_results.csv`, run the two scripts below.

```bash
python scripts/combine_comprehensive.py --input results/my_run/website_https_example_com
python scripts/create_overall_results_csv.py --rundir results/my_run
```

The scores come from the model in the `LLM` column, which judges the screenshots and page snapshots. They are model judgements, not measurements by an accessibility checker, and when `LLM` and `Gen LLM` name the same model, that model is scoring its own adaptation. Treat them as signals for human review.

## Scripts

`scripts/` holds the analysis scripts used in the PersonaLayer study. They combine runs (`combine_comprehensive.py`, `create_overall_results_csv.py`), compute statistics (`analyze_results.py`, `generate_stats_from_overall.py`), make side-by-side screenshots for the expert evaluation (`comparativescreenshot.py`, `combine_screenshots.py`) and generate a Google Apps Script for the expert rating form (`generate_google_form_script.py`, `google_form_script.js`). `generate_test_csvs.py` writes test-case files.

## Study data

`study_data/` holds the benchmark results of the PersonaLayer study (270 scenarios, November 2025), as used in Chapter 3 of the dissertation. These results were produced with an earlier version of this code (see the git history up to commit 07920fc). Since then the tool no longer scrolls a page by 300 pixels after loading it, records a page that the model classifies as a bot check as blocked at once (the earlier code could wait 3 seconds, classify the page again and continue the test if the check had cleared), and ships a three-case example instead of the earlier 675-case test file, so a new run can differ from the published results beyond the normal variation between model calls. See `study_data/README.md` for the columns and how the five scenarios without valid adapted metrics are recorded. The expert ratings are available from the authors on reasonable request.

## Citation

To cite PersonaLayer, please use the [dissertation](https://hanyang.dcollection.net/srch/srchDetail/200001007231?localeParam=en).

```bibtex
@phdthesis{aksu2026dissertation,
  author = {Aksu, Emirhan},
  title  = {The Use of Artificial Intelligence in Web Interface Evaluation and Adaptation for Personalized Web Experiences},
  school = {Hanyang University},
  year   = {2026},
  url    = {https://hanyang.dcollection.net/srch/srchDetail/200001007231}
}
```

## License

Apache License 2.0 (see `LICENSE`). The bundled server in `src/pl_webeval/playwright-mcp-main/` is a modified copy of Microsoft's Playwright MCP (version 0.0.26) with added CSS and JavaScript injection tools. It keeps its own Apache 2.0 license (`src/pl_webeval/playwright-mcp-main/LICENSE`).
