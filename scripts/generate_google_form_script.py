import os

# Directory containing the comparison files
directory = 'comparative_analysis'

# Get all files in the directory
files = os.listdir(directory)

# Extract profile names
profiles = set()
for file in files:
    if file.startswith('comparison_') and file.endswith('.png'):
        # Remove 'comparison_' and the number part
        profile_part = file[len('comparison_'):-4]  # Remove .png
        # Find the last underscore and remove the number
        last_underscore = profile_part.rfind('_')
        if last_underscore != -1:
            profile = profile_part[:last_underscore]
            profiles.add(profile)

# Define the specific order of profiles (matching exact names from files)
ordered_profiles = [
    'Low_Vision',
    'Color_Blindness',
    'Dark_Environment_User',
    'Photophobia_Light_Sensitivity',
    'Reduced_Dexterity',
    'Touchscreen_Optimization',
    'High_Cognitive_Load_Sensitivity',
    'Neurodivergent_eg_Autism_ADHD',
    'Reading_Disorders_eg_Dyslexia',
    'Motion_Sensitivity',
    'Attention_or_Anxiety_Issues',
    'Minimalist_UX_Seeker',
    'Power_User',
    'Multitasker',
    'Visual_Design_Aesthetic_Lover',
    'Speed_Prioritizer',
    'Offline-Slow_Internet_Mode',
    'Personalized_Language_User',
    'Left-handed_User',
    'Language_Variance_User',
    'Voice-Only_User',
    'Impatient_User',
    'Perfectionist',
    'Anxious_User',
    'Curious_Explorer',
    'Rager-Frustrated_Easily',
    'Passive_Scroller',
    'Goal-Oriented_Sprinter',
    'Casual_Multitasker',
    'Delayed_Reactor',
    'Keyboard-Only_Navigator',
    'Visual_Notifications',
    'Captions_&_Transcripts',
    'No_Autoplay_Media',
    'Seizure-Safe_Mode',
    'No_Time_Constraints',
    'Alt_Text_Reader',
    'Visible_Focus_Tracker',
    'Error-Aware_User',
    'Guided_Helper_Mode',
    'Simplified_Language_Mode',
    'Explanation_Clarity_Seeker',
    'Collaborative_Analyzer',
    'Confidence-Limited_User',
    'Temporal_Confidence_Variability'
]

# Filter to only include profiles that exist in our extracted set
sorted_profiles = [profile for profile in ordered_profiles if profile in profiles]

# Generate Google Apps Script code
script_code = """function createUXRatingForm() {
  // Create a new Google Form
  var form = FormApp.create('UX Profile Ratings - Kurly vs Lotteon AI Models');

  // Add a description
  form.setDescription('Rate the performance of AI models (Llama, Gemini, Sonnet) for each UX profile on a scale from -2 (worst) to +2 (best).');

"""

for i, profile in enumerate(sorted_profiles, 1):
    # Replace underscores with spaces for readability
    display_name = profile.replace('_', ' ')
    question_number = f"{i:02d}"
    script_code += f"""  // Add question for {display_name}
  form.addGridItem()
    .setTitle('{question_number}. {display_name}')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

"""

script_code += """
  // Log the form URL
  Logger.log('Form created: ' + form.getPublishedUrl());
}
"""

# Write the script to a file
with open('google_form_script.js', 'w') as f:
    f.write(script_code)

print("Google Apps Script code generated and saved to 'google_form_script.js'")
print("\nInstructions:")
print("1. Go to Google Apps Script: https://script.google.com/")
print("2. Create a new project")
print("3. Copy and paste the code from 'google_form_script.js'")
print("4. Save the project")
print("5. Run the 'createUXRatingForm' function")
print("6. The form will be created and the URL logged in the execution log")
