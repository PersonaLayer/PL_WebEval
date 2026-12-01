#!/usr/bin/env python3
"""
Combine Adapted Screenshots from Three Runs

Creates side-by-side comparisons of adapted screenshots from three different model runs
(Llama, Gemini, Sonnet) for the same website, grouped by test case.
"""

import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv
import random

def get_profile_name(test_dir):
    """Extract UX profile name from test_info.txt."""
    test_info = test_dir / "test_info.txt"
    if test_info.exists():
        with open(test_info, 'r', encoding='utf-8') as f:
            content = f.read()
            for line in content.split('\n'):
                if line.startswith('UX Profile:'):
                    return line.replace('UX Profile:', '').strip()
    return "Unknown"

def create_three_way_comparison(run_dirs, tc_num, output_path, site_prefix):
    """Create a side-by-side comparison of three adapted screenshots."""
    adapted_files = []
    labels = ['Llama', 'Gemini', 'Sonnet']

    for run_dir in run_dirs:
        tc_dir = run_dir / f"{site_prefix}{tc_num}"
        if not tc_dir.exists():
            print(f"Warning: Test case directory not found: {tc_dir}")
            return False

        adapted_png = None
        for file in tc_dir.iterdir():
            if file.name.startswith('adapted_screenshot_') and file.name.endswith('.png'):
                adapted_png = file
                break
        adapted_files.append(adapted_png)

    if not all(adapted_files):
        print(f"Warning: Missing adapted screenshot for TC_{tc_num}")
        return False

    try:
        # Open images
        imgs = [Image.open(f) for f in adapted_files]

        # Get dimensions
        widths, heights = zip(*(img.size for img in imgs))
        max_height = max(heights)
        total_width = sum(widths)

        # Create new image with space for text
        header_height = 80
        combined = Image.new('RGB', (total_width, max_height + header_height), (255, 255, 255))
        draw = ImageDraw.Draw(combined)

        # Try to load a font
        try:
            font_large = ImageFont.truetype("arial.ttf", 24)
            font_small = ImageFont.truetype("arial.ttf", 16)
        except:
            font_large = ImageFont.load_default()
            font_small = ImageFont.load_default()

        # Get profile name from first run
        profile_name = get_profile_name(run_dirs[0] / f"{site_prefix}{tc_num}")

        # Add profile name at the top center
        bbox = draw.textbbox((0, 0), profile_name, font=font_large)
        text_width = bbox[2] - bbox[0]
        draw.text(((total_width - text_width) // 2, 10), profile_name, fill=(0, 0, 0), font=font_large)

        # Paste images side by side
        x_offset = 0
        for i, img in enumerate(imgs):
            # Add label above each image
            bbox = draw.textbbox((0, 0), labels[i], font=font_small)
            label_width = bbox[2] - bbox[0]
            draw.text((x_offset + (widths[i] - label_width) // 2, header_height - 30), labels[i], fill=(0, 0, 0), font=font_small)
            combined.paste(img, (x_offset, header_height))
            x_offset += widths[i]

        # Save combined image
        combined.save(output_path, 'PNG', quality=95)
        return True

    except Exception as e:
        print(f"Error creating comparison for TC_{tc_num}: {e}")
        return False

def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "lotteon":
        # Lotteon runs
        run_dirs = [
            Path("results/run_20251110_185348lottelama/website_https_www_lotteon_com"),  # Llama
            Path("results/run_20251110_204025lotteonG/website_https_www_lotteon_com"),   # Gemini
            Path("results/run_20251110_230713lotteSONET/website_https_www_lotteon_com")  # Sonnet
        ]
        output_dir = Path("comparative_screenshots_lotteon")
        tc_offsets = [136, 181, 226]  # Llama, Gemini, Sonnet
        site_prefix = "www.lotteon.com_TC_"
    else:
        # Kurly runs (default)
        run_dirs = [
            Path("results/run_20251110_195012kurlylama/website_https_www_kurly_com"),  # Llama
            Path("results/run_20251110_220554kurlyG/website_https_www_kurly_com"),     # Gemini
            Path("results/run_20251111_014204kurlySONET/website_https_www_kurly_com")  # Sonnet
        ]
        output_dir = Path("comparative_screenshots_kurly")
        tc_offsets = [406, 451, 496]  # Llama, Gemini, Sonnet
        site_prefix = "www.kurly.com_TC_"

    # Check if all directories exist
    for run_dir in run_dirs:
        if not run_dir.exists():
            print(f"Error: Run directory does not exist: {run_dir}")
            return

    # Create output directory
    output_dir.mkdir(exist_ok=True)

    # Prepare tracking for success and blind-eval mapping
    successful = 0
    mapping_rows = []
    slot_labels = ['A', 'B', 'C']
    random.seed(42)

    for i in range(45):  # 45 test cases
        tc_nums = [offset + i for offset in tc_offsets]
        tc_strs = [f"{tc:05d}" for tc in tc_nums]

        # Get profile name from first run
        profile_name = get_profile_name(run_dirs[0] / f"{site_prefix}{tc_strs[0]}")
        if not profile_name:
            profile_name = f"TC_{tc_strs[0]}"

        # Sanitize filename - keep only alphanumeric and replace everything else with underscore
        import re
        safe_name = re.sub(r'[^a-zA-Z0-9]', '_', profile_name)
        safe_name = re.sub(r'_+', '_', safe_name)  # Remove multiple underscores
        safe_name = safe_name.strip('_')  # Remove leading/trailing underscores
        
        # Truncate if too long
        if len(safe_name) > 30:
            safe_name = safe_name[:27] + '...'
        
        output_filename = f"{i+1:02d}_{safe_name}.png"
        output_path = output_dir / output_filename

        print(f"Processing {profile_name} (TCs: {', '.join(tc_strs)})...")

        # Create comparison with corresponding TCs
        model_names = ['Llama', 'Gemini', 'Sonnet']
        model_entries = []

        # Collect screenshots (or mark missing) for each model
        for model_name, run_dir, tc_str in zip(model_names, run_dirs, tc_strs):
            tc_dir = run_dir / f"{site_prefix}{tc_str}"
            if not tc_dir.exists():
                print(f"Warning: Test case directory not found: {tc_dir}")
                file_path = None
            else:
                adapted_png = None
                for file in tc_dir.iterdir():
                    if file.name.startswith('adapted_screenshot_') and file.name.endswith('.png'):
                        adapted_png = file
                        break
                file_path = adapted_png
            model_entries.append({
                "model_name": model_name,
                "file_path": file_path,
                "tc_str": tc_str,
            })

        # Handle missing screenshots by creating placeholders
        if any(entry["file_path"] is None for entry in model_entries):
            # Determine placeholder size
            existing_file = next((e["file_path"] for e in model_entries if e["file_path"] is not None), None)
            if existing_file is not None:
                temp_img = Image.open(existing_file)
                width, height = temp_img.size
                temp_img.close()
            else:
                width, height = 800, 600

            # Create white placeholder
            placeholder = Image.new('RGB', (width, height), (255, 255, 255))
            draw_placeholder = ImageDraw.Draw(placeholder)
            try:
                placeholder_font = ImageFont.truetype("arial.ttf", 48)
            except:
                placeholder_font = ImageFont.load_default()
            text = "Screenshot\nMissing"
            bbox = draw_placeholder.textbbox((0, 0), text, font=placeholder_font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            draw_placeholder.text(
                ((width - text_width) // 2, (height - text_height) // 2),
                text,
                fill=(128, 128, 128),
                font=placeholder_font,
            )

            # Save placeholder temporarily for each missing entry
            import tempfile
            import os as _os
            for entry in model_entries:
                if entry["file_path"] is None:
                    temp_fd, temp_path = tempfile.mkstemp(suffix='.png')
                    _os.close(temp_fd)
                    placeholder.save(temp_path, 'PNG')
                    entry["file_path"] = temp_path

        try:
            # Randomize model order for blind evaluation
            random.shuffle(model_entries)

            # Open images in randomized order
            imgs = [Image.open(entry["file_path"]) for entry in model_entries]

            # Get dimensions
            widths, heights = zip(*(img.size for img in imgs))
            max_height = max(heights)
            total_width = sum(widths)

            # Create new image with space for text
            header_height = 80
            combined = Image.new('RGB', (total_width, max_height + header_height), (255, 255, 255))
            draw = ImageDraw.Draw(combined)

            # Try to load a font
            try:
                font_large = ImageFont.truetype("arial.ttf", 24)
                font_small = ImageFont.truetype("arial.ttf", 16)
            except:
                font_large = ImageFont.load_default()
                font_small = ImageFont.load_default()

            # Add profile name at the top center
            bbox = draw.textbbox((0, 0), profile_name, font=font_large)
            text_width = bbox[2] - bbox[0]
            draw.text(((total_width - text_width) // 2, 10), profile_name, fill=(0, 0, 0), font=font_large)

            # Paste images side by side with generic labels (A/B/C)
            x_offset = 0
            for k, (img, entry) in enumerate(zip(imgs, model_entries)):
                slot_label = slot_labels[k]
                bbox = draw.textbbox((0, 0), slot_label, font=font_small)
                label_width = bbox[2] - bbox[0]
                draw.text(
                    (x_offset + (widths[k] - label_width) // 2, header_height - 30),
                    slot_label,
                    fill=(0, 0, 0),
                    font=font_small,
                )
                combined.paste(img, (x_offset, header_height))
                x_offset += widths[k]

                # Record mapping for this profile & position
                mapping_rows.append({
                    "profile_index": i + 1,
                    "profile_name": profile_name,
                    "output_filename": output_filename,
                    "position": k + 1,
                    "slot_label": slot_label,
                    "model_name": entry["model_name"],
                    "tc_str": entry["tc_str"],
                })

            # Save combined image
            combined.save(output_path, 'PNG', quality=95)
            successful += 1

        except Exception as e:
            print(f"Error creating comparison for {profile_name}: {e}")

    # Save mapping CSV for blind evaluation
    if mapping_rows:
        mapping_path = Path(f"{output_dir}_mapping.csv")
        with open(mapping_path, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ["profile_index", "profile_name", "output_filename", "position", "slot_label", "model_name", "tc_str"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(mapping_rows)
        print(f"Mapping CSV saved to: {mapping_path}")

    print(f"\nCompleted! Successfully created {successful} out of 45 comparisons.")
    print(f"Results saved to: {output_dir}")

if __name__ == "__main__":
    main()
