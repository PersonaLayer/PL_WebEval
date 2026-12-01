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

# Sort the profiles
sorted_profiles = sorted(profiles)

# Print the profiles
print("Extracted UX Profiles:")
for profile in sorted_profiles:
    print(f"- {profile}")

print(f"\nTotal profiles: {len(sorted_profiles)}")
