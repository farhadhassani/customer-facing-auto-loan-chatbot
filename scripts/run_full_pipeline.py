"""
Run the complete data improvement pipeline end-to-end
"""

import sys
from pathlib import Path

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent))

print("="*80)
print("AUTO LOAN CHATBOT - DATA IMPROVEMENT PIPELINE")
print("="*80)
print()

# Step 1: Analyze and tag
print("\n" + "="*80)
print("STEP 1: Analyzing and tagging dataset")
print("="*80)
from analyze_dataset import analyze_dataset
tagged_data = analyze_dataset("data/training_data.json")

# Step 2: Clean dataset
print("\n" + "="*80)
print("STEP 2: Cleaning and fixing misaligned examples")
print("="*80)
from clean_dataset import clean_dataset
cleaned_data = clean_dataset()

# Step 3: Generate FAQ augmentation
print("\n" + "="*80)
print("STEP 3: Generating FAQ augmentation")
print("="*80)
from augment_faqs import generate_faq_augmentation
augmented_data = generate_faq_augmentation(num_per_topic=15)

# Save augmented data
import json
with open("data/training_data_augmented.json", 'w', encoding='utf-8') as f:
    json.dump(augmented_data, f, indent=2, ensure_ascii=False)

# Step 4: Build final dataset
print("\n" + "="*80)
print("STEP 4: Building final dataset")
print("="*80)
from build_final_dataset import build_final_dataset
final_data = build_final_dataset()

print("\n" + "="*80)
print("✅ PIPELINE COMPLETE")
print("="*80)
print(f"\nFinal dataset: data/training_data_final.json")
print(f"Total examples: {len(final_data)}")
print("\nNext steps:")
print("1. Update training script to use data/training_data_final.json")
print("2. Train model with improved dataset")
print("3. Evaluate qualitative improvements")

