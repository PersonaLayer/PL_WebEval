import json
from pathlib import Path
from src.pl_webeval.report_utils import generate_html_report
from src.pl_webeval.data_models import HomepageResult, TestCase, LLMMetrics, VisualComparison, ExpertAnalysis, AdaptationScore

def convert_visual_comparison(vc_dict):
    """Convert visual comparison dictionary to VisualComparison object."""
    if not vc_dict or not isinstance(vc_dict, dict):
        return None

    try:
        # Convert expert_analysis
        ea_dict = vc_dict.get('expert_analysis', {})
        expert_analysis = ExpertAnalysis(
            accessibility_expert=ea_dict.get('accessibility_expert', {}),
            wcag_expert=ea_dict.get('wcag_expert', {}),
            ux_expert=ea_dict.get('ux_expert', {}),
            visual_critic=ea_dict.get('visual_critic', {}),
            css_analysis=ea_dict.get('css_analysis', {}),
            js_analysis=ea_dict.get('js_analysis', {})
        )

        # Convert adaptation_score
        as_dict = vc_dict.get('adaptation_score', {})
        adaptation_score = AdaptationScore(
            score=int(as_dict.get('score', 0)),
            reasoning=str(as_dict.get('reasoning', '')),
            specific_improvements=list(as_dict.get('specific_improvements', [])),
            missed_opportunities=list(as_dict.get('missed_opportunities', [])),
            wcag_compliance_score=float(as_dict.get('wcag_compliance_score', 0.0)),
            accessibility_impact=str(as_dict.get('accessibility_impact', '')),
            user_experience_impact=str(as_dict.get('user_experience_impact', '')),
            profile_alignment=str(as_dict.get('profile_alignment', '')),
            implementation_quality=str(as_dict.get('implementation_quality', ''))
        )

        return VisualComparison(
            baseline_screenshot_path=str(vc_dict.get('baseline_screenshot_path', '')),
            adapted_screenshot_path=str(vc_dict.get('adapted_screenshot_path', '')),
            baseline_screenshot_b64=str(vc_dict.get('baseline_screenshot_b64', '')),
            adapted_screenshot_b64=str(vc_dict.get('adapted_screenshot_b64', '')),
            comparison_analysis=str(vc_dict.get('comparison_analysis', '')),
            visual_differences=list(vc_dict.get('visual_differences', [])),
            improvement_score=float(vc_dict.get('improvement_score', 0.0)),
            scientific_observations=str(vc_dict.get('scientific_observations', '')),
            expert_analysis=expert_analysis,
            adaptation_score=adaptation_score,
            visual_indicators=list(vc_dict.get('visual_indicators', [])),
            detailed_notes=str(vc_dict.get('detailed_notes', ''))
        )
    except Exception as e:
        print(f"Failed to convert visual comparison: {e}")
        return None

def main():
    import sys
    if len(sys.argv) > 1:
        run_dir = Path(sys.argv[1])
    else:
        run_dir = Path("results/haydibre/website_https_www_lotteon_com")
    print(f"Using run directory: {run_dir}")
    overall_path = run_dir / "overall_results.json"

    if not overall_path.exists():
        print(f"Error: {overall_path} not found")
        return

    with open(overall_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Convert dicts to HomepageResult objects, mapping JSON fields to dataclass fields
    results = []
    for item in data:
        try:
            # Map JSON fields to HomepageResult dataclass fields
            # The JSON has fields like 'test_number', 'timestamp', etc.
            # But HomepageResult expects 'test_case', 'status', 'execution_time', etc.

            # Create TestCase object from available data
            # Extract website from directory path if not in JSON
            website = item.get('website')
            if not website:
                # Extract from path: results/haydibre/website_https_www_lotteon_com -> https://www.lotteon.com
                dir_name = run_dir.name
                if dir_name.startswith('website_'):
                    website_part = dir_name[len('website_'):].replace('_', '/').replace('//', '://')
                    website = f"https://{website_part}"

            test_case = TestCase(
                website=website or '',
                task_goal="",
                task_steps="",
                success_criteria="",
                llm_model=item.get('models_used', {}).get('generation', ''),
                ux_profile=item.get('ux_profile', '')
            )

            # Derive status from bot_detection_encountered
            bot_detected = item.get('bot_detection_encountered', False)
            status = 'blocked' if bot_detected else 'success'

            # Calculate execution time from LLM metrics if available
            execution_time = 0.0
            llm_metrics_list = item.get('llm_metrics_for_test', [])
            if llm_metrics_list:
                total_response_time = sum(m.get('response_time', 0.0) for m in llm_metrics_list)
                execution_time = total_response_time

            # Get screenshots from visual_comparison if available
            visual_comp = convert_visual_comparison(item.get('visual_comparison'))
            baseline_screenshot = ''
            adapted_screenshot = ''
            if visual_comp:
                baseline_screenshot = visual_comp.baseline_screenshot_b64
                adapted_screenshot = visual_comp.adapted_screenshot_b64

            # Create detailed analysis with notes from visual comparison
            detailed_analysis = {}
            if visual_comp and visual_comp.detailed_notes:
                detailed_analysis['notes'] = visual_comp.detailed_notes

            # Map other fields
            result = HomepageResult(
                test_case=test_case,
                status=status,
                execution_time=execution_time,
                baseline_screenshot=baseline_screenshot,
                adapted_screenshot=adapted_screenshot,
                baseline_snapshot=item.get('baseline_snapshot', ''),
                adapted_snapshot=item.get('adapted_snapshot', ''),
                baseline_metrics=item.get('baseline_metrics', {}),
                adapted_metrics=item.get('adapted_metrics'),
                ux_adaptations=item.get('ux_adaptations', []),
                bot_detection_encountered=bot_detected,
                bot_detection_result=item.get('bot_detection_result'),
                visual_comparison=visual_comp,
                error_message=item.get('error_message'),
                llm_metrics=[LLMMetrics(**m) for m in llm_metrics_list],
                test_timestamp=item.get('timestamp', ''),
                detailed_analysis=detailed_analysis
            )
            results.append(result)
        except Exception as e:
            print(f"Skipping item due to error: {e}")
            continue

    # Generate HTML report
    output_path = run_dir / "overall_report.html"
    generate_html_report(results, output_path)

    print(f"HTML report generated: {output_path}")

if __name__ == "__main__":
    main()
