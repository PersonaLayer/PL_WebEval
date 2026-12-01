#!/usr/bin/env python3
"""
Script to optimize the large HTML report by removing embedded base64 images
while keeping all test results visible in one page.
"""

import re
from pathlib import Path
import base64

def optimize_html_report(html_path, output_path=None):
    """Optimize HTML report by replacing base64 images with placeholders."""

    print(f"Optimizing HTML file: {html_path}")

    # Read the HTML file
    with open(html_path, 'r', encoding='utf-8') as f:
        html_content = f.read()

    original_size = len(html_content)
    print(f"Original file size: {original_size:,} characters ({original_size/1024/1024:.1f}MB)")

    # Find all img tags with base64 data
    img_pattern = r'<img[^>]*src="data:image/[^;]+;base64,([^"]*)"[^>]*>'
    img_matches = re.findall(img_pattern, html_content)

    print(f"Found {len(img_matches)} embedded images")

    # Calculate total image data size
    total_image_size = sum(len(match) for match in img_matches)
    print(f"Total image data size: {total_image_size:,} characters ({total_image_size/1024/1024:.1f}MB)")

    # Replace each img tag with a placeholder
    def replace_img_tag(match):
        img_tag = match.group(0)
        base64_data = match.group(1)

        # Extract alt text and class
        alt_match = re.search(r'alt="([^"]*)"', img_tag)
        alt_text = alt_match.group(1) if alt_match else "Screenshot"

        class_match = re.search(r'class="([^"]*)"', img_tag)
        class_name = class_match.group(1) if class_match else "screenshot"

        # Calculate image size
        image_size_kb = len(base64_data) // 1024

        # Create placeholder div
        placeholder = f'''
        <div style="background: #f8f9fa; border: 2px dashed #dee2e6; border-radius: 8px; padding: 20px; text-align: center; color: #6c757d;">
            <div style="font-size: 2em; margin-bottom: 10px;"></div>
            <div style="font-weight: bold; margin-bottom: 5px;">{alt_text}</div>
            <div style="font-size: 0.9em;">Image removed to reduce file size</div>
            <div style="font-size: 0.8em; color: #adb5bd; margin-top: 5px;">Original size: {image_size_kb}KB</div>
        </div>
        '''

        return placeholder

    # Replace all img tags
    optimized_html = re.sub(img_pattern, replace_img_tag, html_content)

    # Also remove any CSS background images with base64
    bg_pattern = r'background-image:\s*url\("data:image/[^"]*"\)'
    optimized_html = re.sub(bg_pattern, 'background-color: #f8f9fa', optimized_html)

    optimized_size = len(optimized_html)
    size_reduction = original_size - optimized_size
    reduction_percent = (size_reduction / original_size) * 100

    print(f"Optimized file size: {optimized_size:,} characters ({optimized_size/1024/1024:.1f}MB)")
    print(f"Size reduction: {size_reduction:,} characters ({reduction_percent:.1f}%)")

    # Determine output path
    if output_path is None:
        html_path_obj = Path(html_path)
        output_path = html_path_obj.parent / f"{html_path_obj.stem}_optimized{html_path_obj.suffix}"

    # Save optimized HTML
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(optimized_html)

    print(f"Optimized HTML saved to: {output_path}")

    # Verify the optimized file still has all test results
    test_count = optimized_html.count('Test ')
    print(f"Test results in optimized file: {test_count}")

    return {
        'original_size': original_size,
        'optimized_size': optimized_size,
        'size_reduction': size_reduction,
        'images_removed': len(img_matches),
        'test_results': test_count,
        'output_path': str(output_path)
    }

def main():
    import sys

    if len(sys.argv) > 1:
        html_file = sys.argv[1]
    else:
        html_file = "results/run_20251111_014204kurlySONET/overall_report.html"

    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    else:
        output_file = None

    html_path = Path(html_file)
    if not html_path.exists():
        print(f"Error: {html_path} not found")
        return

    result = optimize_html_report(html_path, output_file)

    print("\nOptimization Summary:")
    print(f"Original size: {result['original_size']/1024/1024:.1f}MB")
    print(f"Optimized size: {result['optimized_size']/1024/1024:.1f}MB")
    print(f"Reduction: {result['size_reduction']/1024/1024:.1f}MB ({(result['size_reduction']/result['original_size']*100):.1f}%)")
    print(f"Images removed: {result['images_removed']}")
    print(f"Test results preserved: {result['test_results']}")
    print(f"Output file: {result['output_path']}")

if __name__ == "__main__":
    main()
