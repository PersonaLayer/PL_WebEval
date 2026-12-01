import json
import csv
import argparse
from pathlib import Path
from typing import Dict, Any, List

def load_overall_results(json_path: Path) -> List[Dict[str, Any]]:
    """Load overall_results.json file."""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_test_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """Extract key summary information from a test result."""
    test_case = result.get('test_case', {})
    baseline_metrics = result.get('baseline_metrics', {})
    adapted_metrics = result.get('adapted_metrics', {})
    visual_comparison = result.get('visual_comparison', {})
    adaptation_score = visual_comparison.get('adaptation_score', {}) if visual_comparison else {}

    # Calculate delta if both metrics exist
    delta_acc = None
    if baseline_metrics.get('accessibility_score') is not None and adapted_metrics.get('accessibility_score') is not None:
        delta_acc = adapted_metrics['accessibility_score'] - baseline_metrics['accessibility_score']

    # Count LLM tokens
    llm_metrics = result.get('llm_metrics', [])
    total_tokens = sum(m.get('total_tokens', 0) for m in llm_metrics)

    # Extract visual differences summary
    visual_differences = result.get('visual_differences', [])
    visual_diff_summary = '; '.join([f"{d.get('category', '')}: {d.get('description', '')}" for d in visual_differences[:3]])  # Limit to first 3

    return {
        'test_number': result.get('test_number', ''),
        'timestamp': result.get('timestamp', ''),
        'ux_profile': result.get('ux_profile', ''),
        'website': test_case.get('website', ''),
        'status': result.get('status', ''),
        'execution_time': result.get('execution_time', 0),
        'baseline_accessibility': baseline_metrics.get('accessibility_score'),
        'adapted_accessibility': adapted_metrics.get('accessibility_score'),
        'accessibility_improvement': delta_acc,
        'adaptation_score': adaptation_score.get('score'),
        'wcag_compliance': adaptation_score.get('wcag_compliance_score'),
        'comparison_analysis': result.get('comparison_analysis', ''),
        'visual_differences_summary': visual_diff_summary,
        'bot_detected': result.get('bot_detection_encountered', False),
        'total_llm_tokens': total_tokens,
        'test_timestamp': result.get('test_timestamp', ''),
        'error_message': result.get('error_message', '')
    }

def create_overall_results_csv(json_path: Path, csv_path: Path):
    """Create overall_results.csv from overall_results.json."""
    print(f"Loading results from {json_path}...")
    results = load_overall_results(json_path)

    print(f"Processing {len(results)} test results...")
    csv_data = []
    for result in results:
        summary = extract_test_summary(result)
        csv_data.append(summary)

    # Define CSV columns
    fieldnames = [
        'test_number', 'timestamp', 'ux_profile', 'website', 'status', 'execution_time',
        'baseline_accessibility', 'adapted_accessibility', 'accessibility_improvement',
        'adaptation_score', 'wcag_compliance', 'comparison_analysis', 'visual_differences_summary',
        'bot_detected', 'total_llm_tokens', 'test_timestamp', 'error_message'
    ]

    print(f"Writing {len(csv_data)} rows to {csv_path}...")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_data)

    print(f"Successfully created {csv_path}")

def main():
    """Main function to create overall_results.csv."""
    parser = argparse.ArgumentParser(description="Create overall_results.csv from overall_results.json")
    parser.add_argument("--rundir", type=str, required=True, help="Run directory containing overall_results.json")
    args = parser.parse_args()

    run_dir = Path(args.rundir)
    json_path = run_dir / "overall_results.json"
    csv_path = run_dir / "overall_results.csv"

    # Check if files exist
    if not json_path.exists():
        print(f"Error: {json_path} not found")
        return 1

    try:
        create_overall_results_csv(json_path, csv_path)
        print(f"\nSummary table created: {csv_path}")
        print("This CSV contains key metrics for each test result, suitable for analysis in Excel, R, or Python.")
        return 0
    except Exception as e:
        print(f"Error creating CSV: {e}")
        return 1

if __name__ == "__main__":
    exit(main())
