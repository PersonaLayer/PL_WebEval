import json
import argparse
from pathlib import Path

def combine_comprehensive_results(base_dir: Path, output_file: Path = None):
    """
    Combine comprehensive_analysis.json files from subdirectories into overall_results.json

    Args:
        base_dir: Directory containing subdirectories with comprehensive_analysis.json files
        output_file: Optional output file path (defaults to base_dir.parent / "overall_results.json")
    """
    if not base_dir.exists():
        print(f"Error: Directory {base_dir} does not exist")
        return False

    results = []
    processed_count = 0

    print(f"Scanning directory: {base_dir}")

    for subdir in base_dir.iterdir():
        if subdir.is_dir():
            json_file = subdir / "comprehensive_analysis.json"
            if json_file.exists():
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    results.append(data)
                    processed_count += 1
                    print(f"  Processed: {subdir.name}")
                except Exception as e:
                    print(f"   Error reading {json_file}: {e}")
            else:
                print(f"   Skipped: {subdir.name} (no comprehensive_analysis.json)")

    if not results:
        print("No comprehensive_analysis.json files found")
        return False

    # Default output location
    if output_file is None:
        output_file = base_dir.parent / "overall_results.json"

    # Ensure output directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving {len(results)} results to: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    print(f"Successfully combined {processed_count} test results")
    return True

def main():
    parser = argparse.ArgumentParser(description="Combine comprehensive analysis results from multiple test directories")
    parser.add_argument("--input", "-i", type=str, help="Input directory containing subdirectories with comprehensive_analysis.json files")
    parser.add_argument("--output", "-o", type=str, help="Output JSON file path (optional)")

    args = parser.parse_args()

    if args.input:
        base_dir = Path(args.input)
    else:
        # Default to the current run directory structure
        base_dir = Path("results/run_20251109_091208/website_https_www_kurly_com")

    output_file = Path(args.output) if args.output else None

    success = combine_comprehensive_results(base_dir, output_file)
    if success:
        print("\nResults combined successfully!")
        print("Next, use generate_stats_from_overall.py or create_overall_results_csv.py for further analysis.")
    else:
        print("\nFailed to combine results")
        exit(1)

if __name__ == "__main__":
    main()
