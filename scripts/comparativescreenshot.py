#!/usr/bin/env python3
"""
Comparative Screenshot Generator

Creates side-by-side comparisons of adapted screenshots from two different websites,
grouped by UX profile with matching test cases.
"""

import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from collections import defaultdict
import argparse

def load_overall_results(results_dir):
    """Load overall results JSON to get test case mappings."""
    results_file = results_dir / "overall_results.json"
    if not results_file.exists():
        return {}

    with open(results_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Create mapping of ux_profile -> list of test cases
    profile_mapping = defaultdict(list)
    for item in data:
        profile = item.get('ux_profile', 'Unknown')
        test_number = item.get('test_number', '')
        profile_mapping[profile].append({
            'test_number': test_number,
            'timestamp': item.get('timestamp', ''),
            'bot_detected': item.get('bot_detection_encountered', False)
        })

    return profile_mapping

def find_matching_test_cases(dir1, dir2, profile):
    """Find test cases with the same profile from both directories."""
    matches = []

    # Get all test case directories (any directory with _TC_ in the name)
    dir1_cases = [d for d in dir1.iterdir() if d.is_dir() and '_TC_' in d.name]
    dir2_cases = [d for d in dir2.iterdir() if d.is_dir() and '_TC_' in d.name]

    # Group by profile from test_info.txt
    dir1_profile_cases = []
    dir2_profile_cases = []

    for case_dir in dir1_cases:
        test_info = case_dir / "test_info.txt"
        if test_info.exists():
            with open(test_info, 'r', encoding='utf-8') as f:
                content = f.read()
                if f"UX Profile: {profile}" in content:
                    dir1_profile_cases.append(case_dir)

    for case_dir in dir2_cases:
        test_info = case_dir / "test_info.txt"
        if test_info.exists():
            with open(test_info, 'r', encoding='utf-8') as f:
                content = f.read()
                if f"UX Profile: {profile}" in content:
                    dir2_profile_cases.append(case_dir)

    # Sort by test case number to ensure consistent matching
    dir1_profile_cases.sort(key=lambda x: int(x.name.split('_TC_')[1]))
    dir2_profile_cases.sort(key=lambda x: int(x.name.split('_TC_')[1]))

    # Match by index (first with first, second with second, etc.)
    for i, (case1, case2) in enumerate(zip(dir1_profile_cases, dir2_profile_cases)):
        matches.append((case1, case2))

    return matches

def create_side_by_side_comparison(case1_dir, case2_dir, output_path, profile):
    """Create a side-by-side comparison image."""
    # Find adapted screenshot files
    adapted_files = []
    for case_dir in [case1_dir, case2_dir]:
        adapted_png = None
        for file in case_dir.iterdir():
            if file.name.startswith('adapted_screenshot_') and file.name.endswith('.png'):
                adapted_png = file
                break
        adapted_files.append(adapted_png)

    if not all(adapted_files):
        print(f"Warning: Missing adapted screenshot for comparison: {case1_dir.name} vs {case2_dir.name}")
        return False

    try:
        # Open images
        img1 = Image.open(adapted_files[0])
        img2 = Image.open(adapted_files[1])

        # Get dimensions
        width1, height1 = img1.size
        width2, height2 = img2.size

        # Use the maximum height and sum of widths
        max_height = max(height1, height2)
        total_width = width1 + width2

        # Create new image
        combined = Image.new('RGB', (total_width, max_height + 100), (255, 255, 255))
        draw = ImageDraw.Draw(combined)

        # Try to load a font
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()

        # Paste images side by side
        combined.paste(img1, (0, 50))
        combined.paste(img2, (width1, 50))

        # Add labels
        site1_name = case1_dir.name.split('_TC_')[0].replace('www.', '').replace('.', '')
        site2_name = case2_dir.name.split('_TC_')[0].replace('www.', '').replace('.', '')
        test_num = case1_dir.name.split('_TC_')[1]

        draw.text((10, 10), f"{site1_name.upper()} - {profile}", fill=(0, 0, 0), font=font)
        draw.text((width1 + 10, 10), f"{site2_name.upper()} - {profile}", fill=(0, 0, 0), font=font)
        draw.text((10, max_height + 60), f"Test Case: {test_num}", fill=(0, 0, 0), font=font)

        # Save combined image
        combined.save(output_path, 'PNG', quality=95)
        return True

    except Exception as e:
        print(f"Error creating comparison for {case1_dir.name} vs {case2_dir.name}: {e}")
        return False

def generate_comparison_html(dir1, dir2, comparisons, output_dir):
    """Generate HTML report with all comparisons and statistics."""

    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Comparative Screenshot Analysis</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }}
        .container {{ max-width: 1600px; margin: 0 auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 20px 60px rgba(0,0,0,0.3); }}
        .header {{ text-align: center; margin-bottom: 40px; border-bottom: 3px solid #667eea; padding-bottom: 30px; }}
        h1 {{ color: #2d3748; font-size: 2.5em; margin-bottom: 10px; }}
        .subtitle {{ color: #718096; font-size: 1.2em; margin-bottom: 15px; }}
        .comparison-section {{ margin: 40px 0; border: 1px solid #e2e8f0; border-radius: 12px; overflow: hidden; }}
        .comparison-header {{ background: linear-gradient(135deg, #f6f8fb 0%, #e9ecef 100%); padding: 20px; border-bottom: 2px solid #e2e8f0; }}
        .comparison-header h3 {{ margin: 0; color: #2d3748; font-size: 1.4em; }}
        .comparison-content {{ padding: 25px; }}
        .comparison-image {{ max-width: 100%; height: auto; border: 2px solid #e2e8f0; border-radius: 8px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }}
        .stats-section {{ background: #f7fafc; padding: 30px; border-radius: 12px; margin: 40px 0; }}
        .stats-header {{ text-align: center; color: #2d3748; margin-bottom: 30px; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; }}
        .stats-item {{ text-align: center; padding: 20px; background: white; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
        .stats-value {{ font-size: 2em; font-weight: bold; color: #2d3748; }}
        .stats-label {{ color: #718096; font-size: 0.9em; text-transform: uppercase; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Comparative Screenshot Analysis</h1>
            <div class="subtitle">Side-by-side UX Profile Adaptations: {dir1.name.replace('website_', '').replace('_', '/')} vs {dir2.name.replace('website_', '').replace('_', '/')}</div>
            <p style="color: #718096;">Generated: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>

        <div class="stats-section">
            <h2 class="stats-header">Comparison Statistics</h2>
            <div class="stats-grid">
"""

    # Calculate statistics
    total_comparisons = sum(len(comps) for comps in comparisons.values())
    total_profiles = len(comparisons)

    html_content += f"""
                <div class="stats-item">
                    <div class="stats-value">{total_profiles}</div>
                    <div class="stats-label">UX Profiles</div>
                </div>
                <div class="stats-item">
                    <div class="stats-value">{total_comparisons}</div>
                    <div class="stats-label">Comparisons</div>
                </div>
                <div class="stats-item">
                    <div class="stats-value">{dir1.name.replace('website_', '').replace('_', '/')}</div>
                    <div class="stats-label">Website 1</div>
                </div>
                <div class="stats-item">
                    <div class="stats-value">{dir2.name.replace('website_', '').replace('_', '/')}</div>
                    <div class="stats-label">Website 2</div>
                </div>
            </div>
        </div>
"""

    # Add comparisons by profile
    for profile, comp_list in comparisons.items():
        if not comp_list:
            continue

        html_content += f"""
        <div class="comparison-section">
            <div class="comparison-header">
                <h3>{profile} Adaptations ({len(comp_list)} comparisons)</h3>
            </div>
            <div class="comparison-content">
"""

        for i, (img_path, case1_dir, case2_dir) in enumerate(comp_list):
            test_num = case1_dir.name.split('_TC_')[1]
            html_content += f"""
                <div style="margin: 30px 0;">
                    <h4>Test Case {test_num}</h4>
                    <img src="{img_path}" class="comparison-image" alt="Comparison {profile} - {test_num}">
                </div>
"""

        html_content += """
            </div>
        </div>
"""

    html_content += """
    </div>
</body>
</html>"""

    # Save HTML report
    html_path = output_dir / "comparative_analysis.html"
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"Comparative analysis HTML generated: {html_path}")

def get_profiles_from_directories(dir_path):
    """Get all unique profiles from test directories."""
    profiles = set()

    # Get all test case directories
    test_dirs = [d for d in dir_path.iterdir() if d.is_dir() and '_TC_' in d.name]

    for test_dir in test_dirs:
        test_info = test_dir / "test_info.txt"
        if test_info.exists():
            try:
                with open(test_info, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # Extract profile from line like "UX Profile: Low Vision"
                    for line in content.split('\n'):
                        if line.startswith('UX Profile:'):
                            profile = line.replace('UX Profile:', '').strip()
                            profiles.add(profile)
                            break
            except Exception as e:
                print(f"Warning: Could not read {test_info}: {e}")

    return profiles

def main():
    parser = argparse.ArgumentParser(description='Create comparative screenshot analysis')
    parser.add_argument('dir1', help='First results directory')
    parser.add_argument('dir2', help='Second results directory')
    parser.add_argument('--output', '-o', default='comparative_results', help='Output directory name')

    args = parser.parse_args()

    dir1_path = Path(args.dir1)
    dir2_path = Path(args.dir2)
    output_dir = Path(args.output)

    if not dir1_path.exists() or not dir2_path.exists():
        print("Error: One or both input directories do not exist")
        return

    # Create output directory
    output_dir.mkdir(exist_ok=True)

    # Get profiles from actual test directories
    profiles1 = get_profiles_from_directories(dir1_path)
    profiles2 = get_profiles_from_directories(dir2_path)

    # Get common profiles
    common_profiles = profiles1 & profiles2

    print(f"Found {len(common_profiles)} common profiles between the two directories")
    print(f"Profiles: {sorted(common_profiles)}")

    comparisons = {}

    for profile in sorted(common_profiles):
        print(f"Processing profile: {profile}")

        # Find matching test cases
        matches = find_matching_test_cases(dir1_path, dir2_path, profile)

        if not matches:
            print(f"  No matching test cases found for {profile}")
            continue

        profile_comparisons = []

        for case1_dir, case2_dir in matches:
            test_num = case1_dir.name.split('_TC_')[1]
            output_filename = f"comparison_{profile.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '').replace('.', '')}_{test_num}.png"
            output_path = output_dir / output_filename

            print(f"  Creating comparison: {case1_dir.name} vs {case2_dir.name}")

            if create_side_by_side_comparison(case1_dir, case2_dir, output_path, profile):
                # Store relative path for HTML
                profile_comparisons.append((output_filename, case1_dir, case2_dir))

        comparisons[profile] = profile_comparisons

    # Generate HTML report
    generate_comparison_html(dir1_path, dir2_path, comparisons, output_dir)

    print(f"\nComparative analysis complete! Results saved to: {output_dir}")

if __name__ == "__main__":
    main()
