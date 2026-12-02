import csv
import os
from pathlib import Path

# Define the sites. Only list websites you own or whose terms allow automated access,
# and keep runs small. The default is the reserved example domain, so that nobody runs
# the tool against company websites by default.
sites = [
    "https://example.com",
]

# Define the LLMs
llms = [
    "meta-llama/llama-4-maverick",
    "google/gemini-2.5-flash",
    "anthropic/claude-sonnet-4"
]

# Define all 45 UX profiles
ux_profiles = [
    "Low Vision",
    "Color Blindness",
    "Dark Environment User",
    "Photophobia (Light Sensitivity)",
    "Reduced Dexterity",
    "Touchscreen Optimization",
    "High Cognitive Load Sensitivity",
    "Neurodivergent (e.g., Autism, ADHD)",
    "Reading Disorders (e.g., Dyslexia)",
    "Motion Sensitivity",
    "Attention or Anxiety Issues",
    "Minimalist UX Seeker",
    "Power User",
    "Multitasker",
    "Visual Design Aesthetic Lover",
    "Speed Prioritizer",
    "Offline-Slow Internet Mode",
    "Personalized Language User",
    "Left-handed User",
    "Language Variance User",
    "Voice-Only User",
    "Impatient User",
    "Perfectionist",
    "Anxious User",
    "Curious Explorer",
    "Rager-Frustrated Easily",
    "Passive Scroller",
    "Goal-Oriented Sprinter",
    "Casual Multitasker",
    "Delayed Reactor",
    "Keyboard-Only Navigator",
    "Visual Notifications",
    "Captions & Transcripts",
    "No Autoplay Media",
    "Seizure-Safe Mode",
    "No Time Constraints",
    "Alt Text Reader",
    "Visible Focus Tracker",
    "Error-Aware User",
    "Guided Helper Mode",
    "Simplified Language Mode",
    "Explanation Clarity Seeker",
    "Collaborative Analyzer",
    "Confidence-Limited User",
    "Temporal Confidence Variability"
]

# Create output directory
output_dir = Path(__file__).parent.parent / "data"
output_dir.mkdir(exist_ok=True)

# Generate smoketest CSV (one test per site: first LLM, first profile)
smoketest_file = output_dir / "smoketest_sites.csv"
with open(smoketest_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(["Website", "Task Goal", "Task Steps", "Success Criteria", "LLM", "Gen LLM", "Ux Profile", "TestCaseID", "Status"])
    
    test_id = 1
    llm = llms[0]  # Use first LLM (meta-llama/llama-4-maverick)
    profile = ux_profiles[0]  # Use first profile (Low Vision)
    
    for site in sites:
        writer.writerow([
            site,
            "Evaluate homepage UX and accessibility",
            "Load homepage; analyze baseline; apply UX adaptation; analyze adapted",
            "Page loads and analysis completes",
            llm,  # LLM (evaluation model)
            llm,  # Gen LLM (generation model)
            profile,
            f"TC_SMOKE_{test_id:03d}",
            ""
        ])
        test_id += 1

print(f"[SUCCESS] Generated smoketest CSV: {smoketest_file}")
print(f"   Total tests: {test_id - 1}")

# Generate full test CSV (sites x 3 LLMs x 45 profiles; 135 tests per site)
full_test_file = output_dir / "test_cases_full_suite.csv"
with open(full_test_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(["Website", "Task Goal", "Task Steps", "Success Criteria", "LLM", "Gen LLM", "Ux Profile", "TestCaseID", "Status"])
    
    test_id = 1
    
    for site in sites:
        for llm in llms:
            for profile in ux_profiles:
                writer.writerow([
                    site,
                    "Evaluate homepage UX and accessibility",
                    "Load homepage; analyze baseline; apply UX adaptation; analyze adapted",
                    "Page loads and analysis completes",
                    llm,  # LLM (evaluation model)
                    llm,  # Gen LLM (generation model)
                    profile,
                    f"TC_{test_id:05d}",
                    ""
                ])
                test_id += 1

print(f"[SUCCESS] Generated full test suite CSV: {full_test_file}")
print(f"   Total tests: {test_id - 1}")

# Generate summary statistics
print("\n--- Test Suite Summary ---")
print(f"   Sites: {len(sites)}")
print(f"   LLMs: {len(llms)}")
print(f"   UX Profiles: {len(ux_profiles)}")
print(f"   Smoketest: {len(sites)} tests")
print(f"   Full Suite: {len(sites) * len(llms) * len(ux_profiles)} tests")