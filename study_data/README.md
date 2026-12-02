# PersonaLayer benchmark data (November 2025)

This folder holds the automated benchmark results of the PersonaLayer study reported in Chapter 3 of the dissertation:

> Aksu, E. (2026). *The Use of Artificial Intelligence in Web Interface Evaluation and Adaptation for Personalized Web Experiences* [Ph.D. dissertation]. Hanyang University. [https://hanyang.dcollection.net/srch/srchDetail/200001007231](https://hanyang.dcollection.net/srch/srchDetail/200001007231?localeParam=en)

PL_WebEval ran 270 adaptation scenarios in November 2025: 45 UX personas × 2 Korean e-commerce websites (Kurly, LotteON) × 3 models (Llama-4-Maverick, Gemini-2.5-Flash, Claude-Sonnet-4, called through OpenRouter).

## File

`personalayer_benchmark_2025-11.csv`: one row per scenario (270 rows).

| Column | Meaning |
|---|---|
| `persona_id`, `persona`, `category` | persona, as in the taxonomy table of the dissertation (45 personas, 8 categories) |
| `site`, `site_url` | evaluated website (homepage) |
| `model` | OpenRouter model identifier |
| `baseline_accessibility`, `adapted_accessibility` | accessibility score (0–100) before and after adaptation |
| `delta_accessibility` | adapted − baseline |
| `delta_readability` | text readability score, adapted − baseline |
| `delta_visual_complexity` | visual complexity score (higher = more cluttered), baseline − adapted, so that a positive value means improvement, as for the other two |
| `valid_adapted_metrics` | `no` for the five scenarios described below |

All scores, including the baselines, are **self-assessed by the evaluated model**, so the baseline of the same page can differ between models. They are not independent accessibility measurements.

## Scenarios without valid adapted metrics

In five Claude-Sonnet-4 scenarios the pipeline could not extract valid adapted metrics from the adapted page: Low Vision, Personalized Language User and Left-handed User on Kurly, and Low Vision and Language Variance User on LotteON. As in the dissertation, these five are recorded as no change (all three deltas = 0), and `adapted_accessibility` is left empty.

With this rule, the file reproduces the automated-metric results of Chapter 3 (the accessibility, readability and visual complexity tables). Analyses that use the expert ratings cannot be recomputed from this file.

## Not included

- Screenshots and page snapshots (large, and they contain third-party website content).
- The expert ratings (1,620 ratings by six UX/UI experts), available from the authors on reasonable request. The pilot-study ratings are printed in full in the dissertation.

## Citation

Please cite the dissertation above when using these data.
