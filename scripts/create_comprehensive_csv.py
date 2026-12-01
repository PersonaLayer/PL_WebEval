import json
import csv
import argparse
from pathlib import Path
from typing import Dict, Any, List

def load_overall_results(json_path: Path) -> List[Dict[str, Any]]:
    """Load overall_results.json file."""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def flatten_dict(d: Dict, prefix: str = '') -> Dict:
    """Flatten a nested dictionary with prefixed keys."""
    flattened = {}
    for key, value in d.items():
        new_key = f"{prefix}_{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_dict(value, new_key))
        elif isinstance(value, list):
            # Convert lists to semicolon-separated strings
            if value and isinstance(value[0], dict):
                # For lists of dicts, take first few items
                flattened[new_key] = '; '.join([str(item) for item in value[:3]])
            else:
                flattened[new_key] = '; '.join([str(item) for item in value])
        else:
            flattened[new_key] = value
    return flattened

def extract_comprehensive_data(result: Dict[str, Any]) -> Dict[str, Any]:
    """Extract comprehensive information from a test result for CSV export."""

    # Basic test information
    data = {
        'test_number': result.get('test_number', ''),
        'timestamp': result.get('timestamp', ''),
        'ux_profile': result.get('ux_profile', ''),
        'website': result.get('website', ''),
        'status': result.get('status', ''),
        'execution_time': result.get('execution_time', 0),
        'bot_detection_encountered': result.get('bot_detection_encountered', False),
        'error_message': result.get('error_message', ''),
    }

    # Test case information
    test_case = result.get('test_case', {})
    data.update({
        'test_case_website': test_case.get('website', ''),
        'test_case_task_goal': test_case.get('task_goal', ''),
        'test_case_task_steps': test_case.get('task_steps', ''),
        'test_case_success_criteria': test_case.get('success_criteria', ''),
        'test_case_llm_model': test_case.get('llm_model', ''),
        'test_case_ux_profile': test_case.get('ux_profile', ''),
    })

    # Baseline metrics
    baseline_metrics = result.get('baseline_metrics', {})
    if baseline_metrics:
        data.update({
            'baseline_load_time': baseline_metrics.get('load_time', 0),
            'baseline_screenshot_size_bytes': baseline_metrics.get('screenshot_size_bytes', 0),
            'baseline_html_size_bytes': baseline_metrics.get('html_size_bytes', 0),
            'baseline_elements_count': baseline_metrics.get('elements_count', 0),
            'baseline_interactive_elements_count': baseline_metrics.get('interactive_elements_count', 0),
            'baseline_accessibility_score': baseline_metrics.get('accessibility_score', 0),
            'baseline_visual_complexity_score': baseline_metrics.get('visual_complexity_score', 0),
            'baseline_color_contrast_issues': baseline_metrics.get('color_contrast_issues', 0),
            'baseline_text_readability_score': baseline_metrics.get('text_readability_score', 0),
            'baseline_adaptation_effectiveness_score': baseline_metrics.get('adaptation_effectiveness_score', 0),
        })

    # Adapted metrics
    adapted_metrics = result.get('adapted_metrics', {})
    if adapted_metrics:
        data.update({
            'adapted_load_time': adapted_metrics.get('load_time', 0),
            'adapted_screenshot_size_bytes': adapted_metrics.get('screenshot_size_bytes', 0),
            'adapted_html_size_bytes': adapted_metrics.get('html_size_bytes', 0),
            'adapted_elements_count': adapted_metrics.get('elements_count', 0),
            'adapted_interactive_elements_count': adapted_metrics.get('interactive_elements_count', 0),
            'adapted_accessibility_score': adapted_metrics.get('accessibility_score', 0),
            'adapted_visual_complexity_score': adapted_metrics.get('visual_complexity_score', 0),
            'adapted_color_contrast_issues': adapted_metrics.get('color_contrast_issues', 0),
            'adapted_text_readability_score': adapted_metrics.get('text_readability_score', 0),
            'adapted_adaptation_effectiveness_score': adapted_metrics.get('adaptation_effectiveness_score', 0),
        })

    # Calculate improvements
    if baseline_metrics and adapted_metrics:
        for metric in ['accessibility_score', 'visual_complexity_score', 'text_readability_score', 'adaptation_effectiveness_score']:
            baseline_val = baseline_metrics.get(metric, 0)
            adapted_val = adapted_metrics.get(metric, 0)
            if baseline_val is not None and adapted_val is not None:
                data[f'{metric}_improvement'] = adapted_val - baseline_val

        # Special handling for color contrast issues (lower is better)
        baseline_contrast = baseline_metrics.get('color_contrast_issues', 0)
        adapted_contrast = adapted_metrics.get('color_contrast_issues', 0)
        if baseline_contrast is not None and adapted_contrast is not None:
            data['color_contrast_issues_improvement'] = baseline_contrast - adapted_contrast  # Positive means improvement

    # UX Adaptations
    ux_adaptations = result.get('ux_adaptations', [])
    data['ux_adaptations_count'] = len(ux_adaptations)
    if ux_adaptations:
        adaptations_summary = []
        for i, adapt in enumerate(ux_adaptations[:5]):  # Limit to first 5
            summary = f"{adapt.get('type', 'N/A')}: {adapt.get('description', 'N/A')}"
            adaptations_summary.append(summary)
        data['ux_adaptations_summary'] = '; '.join(adaptations_summary)

    # Bot detection result
    bot_detection_result = result.get('bot_detection_result', {})
    if bot_detection_result:
        data.update({
            'bot_detection_type': bot_detection_result.get('detection_type', ''),
            'bot_detection_confidence': bot_detection_result.get('confidence_score', 0),
            'bot_detection_action': bot_detection_result.get('recommended_action', ''),
            'bot_detection_llm_reasoning': bot_detection_result.get('llm_reasoning', ''),
        })

    # Visual comparison
    visual_comparison = result.get('visual_comparison', {})
    if visual_comparison:
        data.update({
            'visual_comparison_analysis': visual_comparison.get('comparison_analysis', ''),
            'visual_improvement_score': visual_comparison.get('improvement_score', 0),
            'visual_scientific_observations': visual_comparison.get('scientific_observations', ''),
            'visual_detailed_notes': visual_comparison.get('detailed_notes', ''),
        })

        # Visual differences
        visual_differences = visual_comparison.get('visual_differences', [])
        data['visual_differences_count'] = len(visual_differences)
        if visual_differences:
            differences_summary = []
            for diff in visual_differences[:5]:  # Limit to first 5
                summary = f"{diff.get('category', 'N/A')}: {diff.get('description', 'N/A')} (Impact: {diff.get('impact', 'N/A')})"
                differences_summary.append(summary)
            data['visual_differences_summary'] = '; '.join(differences_summary)

        # Visual indicators
        visual_indicators = visual_comparison.get('visual_indicators', [])
        data['visual_indicators_count'] = len(visual_indicators)
        if visual_indicators:
            indicators_summary = []
            for indicator in visual_indicators[:3]:  # Limit to first 3
                indicators_summary.append(str(indicator))
            data['visual_indicators_summary'] = '; '.join(indicators_summary)

        # Adaptation score
        adaptation_score = visual_comparison.get('adaptation_score', {})
        if adaptation_score:
            data.update({
                'adaptation_score': adaptation_score.get('score', 0),
                'adaptation_score_reasoning': adaptation_score.get('reasoning', ''),
                'adaptation_score_wcag_compliance': adaptation_score.get('wcag_compliance_score', 0),
                'adaptation_score_accessibility_impact': adaptation_score.get('accessibility_impact', ''),
                'adaptation_score_user_experience_impact': adaptation_score.get('user_experience_impact', ''),
                'adaptation_score_profile_alignment': adaptation_score.get('profile_alignment', ''),
                'adaptation_score_implementation_quality': adaptation_score.get('implementation_quality', ''),
            })

            # Specific improvements and missed opportunities
            specific_improvements = adaptation_score.get('specific_improvements', [])
            data['adaptation_score_specific_improvements'] = '; '.join(specific_improvements[:3])

            missed_opportunities = adaptation_score.get('missed_opportunities', [])
            data['adaptation_score_missed_opportunities'] = '; '.join(missed_opportunities[:3])

        # Expert analysis
        expert_analysis = visual_comparison.get('expert_analysis', {})
        if expert_analysis:
            for expert_type in ['accessibility_expert', 'wcag_expert', 'ux_expert', 'visual_critic']:
                expert_data = expert_analysis.get(expert_type, {})
                if expert_data:
                    data[f'expert_analysis_{expert_type}'] = str(expert_data)

            # CSS and JS analysis
            css_analysis = expert_analysis.get('css_analysis', {})
            if css_analysis:
                data['expert_analysis_css_analysis'] = str(css_analysis)

            js_analysis = expert_analysis.get('js_analysis', {})
            if js_analysis:
                data['expert_analysis_js_analysis'] = str(js_analysis)

    # LLM Metrics
    llm_metrics = result.get('llm_metrics', [])
    data['llm_metrics_count'] = len(llm_metrics)
    total_tokens = 0
    total_response_time = 0

    if llm_metrics:
        for i, metric in enumerate(llm_metrics[:3]):  # Limit to first 3
            data.update({
                f'llm_metric_{i+1}_model': metric.get('model', ''),
                f'llm_metric_{i+1}_prompt_tokens': metric.get('prompt_tokens', 0),
                f'llm_metric_{i+1}_completion_tokens': metric.get('completion_tokens', 0),
                f'llm_metric_{i+1}_total_tokens': metric.get('total_tokens', 0),
                f'llm_metric_{i+1}_response_time': metric.get('response_time', 0),
                f'llm_metric_{i+1}_analysis_type': metric.get('analysis_type', ''),
                f'llm_metric_{i+1}_timestamp': metric.get('timestamp', ''),
            })
            total_tokens += metric.get('total_tokens', 0)
            total_response_time += metric.get('response_time', 0)

    data['llm_total_tokens'] = total_tokens
    data['llm_total_response_time'] = total_response_time

    # Test timestamp
    data['test_timestamp'] = result.get('test_timestamp', '')

    # Detailed analysis
    detailed_analysis = result.get('detailed_analysis', {})
    if detailed_analysis:
        data['detailed_analysis_notes'] = detailed_analysis.get('notes', '')

    return data

def create_comprehensive_csv(json_path: Path, csv_path: Path):
    """Create comprehensive CSV from overall_results.json with all HTML report data."""
    print(f"Loading results from {json_path}...")
    results = load_overall_results(json_path)

    print(f"Processing {len(results)} test results...")
    csv_data = []
    for result in results:
        comprehensive_data = extract_comprehensive_data(result)
        csv_data.append(comprehensive_data)

    # Get all possible fieldnames from the data
    fieldnames = set()
    for row in csv_data:
        fieldnames.update(row.keys())
    fieldnames = sorted(fieldnames)

    print(f"Writing {len(csv_data)} rows with {len(fieldnames)} columns to {csv_path}...")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_data)

    print(f"Successfully created comprehensive CSV: {csv_path}")

def main():
    """Main function to create comprehensive CSV."""
    parser = argparse.ArgumentParser(description="Create comprehensive CSV from overall_results.json (equivalent to HTML report without images)")
    parser.add_argument("--rundir", type=str, required=True, help="Run directory containing overall_results.json")
    parser.add_argument("--output", type=str, help="Output CSV filename (default: comprehensive_results.csv)")
    args = parser.parse_args()

    run_dir = Path(args.rundir)
    json_path = run_dir / "overall_results.json"

    output_filename = args.output or "comprehensive_results.csv"
    csv_path = run_dir / output_filename

    # Check if files exist
    if not json_path.exists():
        print(f"Error: {json_path} not found")
        return 1

    try:
        create_comprehensive_csv(json_path, csv_path)
        print(f"\nComprehensive CSV created: {csv_path}")
        print("This CSV contains all information from the HTML report (excluding images), suitable for analysis in Excel, R, or Python.")
        return 0
    except Exception as e:
        print(f"Error creating CSV: {e}")
        return 1

if __name__ == "__main__":
    import sys
    exit(main())
