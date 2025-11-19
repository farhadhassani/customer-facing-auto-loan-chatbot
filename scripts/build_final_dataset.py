"""
Merge cleaned dataset with augmented FAQs and create final training set
Down-samples generic patterns and shuffles everything
"""

import json
import random
from pathlib import Path
from collections import Counter

def is_macro_answer(answer: str) -> bool:
    """Check if answer is a generic macro (same as in analyze_dataset.py)"""
    answer_lower = answer.lower()
    macro_patterns = [
        "your payment amount and due date are specified in your loan agreement",
        "we understand that financial situations can change, and we're here to help",
        "you can reach our customer service team by phone at 1-800-xxx-xxxx",
        "i can help you with questions about your auto loan, including interest rates",
    ]
    for pattern in macro_patterns:
        if pattern in answer_lower and len(answer) < 300:
            return True
    return False

def build_final_dataset(
    cleaned_file: str = "data/training_data_cleaned.json",
    augmented_file: str = "data/training_data_augmented.json",
    output_file: str = "data/training_data_final.json",
    max_macro_ratio: float = 0.15  # Max 15% of dataset can be generic macros
):
    """Build final training dataset"""
    print("📥 Loading datasets...")
    
    # Load cleaned data
    with open(cleaned_file, 'r', encoding='utf-8') as f:
        cleaned_data = json.load(f)
    print(f"  ✅ Loaded {len(cleaned_data)} cleaned examples")
    
    # Load augmented FAQs
    with open(augmented_file, 'r', encoding='utf-8') as f:
        augmented_data = json.load(f)
    print(f"  ✅ Loaded {len(augmented_data)} augmented FAQ examples")
    
    # Separate macros from non-macros in cleaned data
    macro_examples = []
    non_macro_examples = []
    
    for example in cleaned_data:
        if is_macro_answer(example.get('answer', '')):
            macro_examples.append(example)
        else:
            non_macro_examples.append(example)
    
    print(f"\n📊 Dataset composition:")
    print(f"  - Non-macro examples: {len(non_macro_examples)}")
    print(f"  - Macro examples: {len(macro_examples)}")
    print(f"  - Augmented FAQs: {len(augmented_data)}")
    
    # Calculate how many macros to keep
    total_non_macro = len(non_macro_examples) + len(augmented_data)
    max_macros = int(total_non_macro * max_macro_ratio / (1 - max_macro_ratio))
    
    if len(macro_examples) > max_macros:
        print(f"\n⚠️  Down-sampling macros from {len(macro_examples)} to {max_macros}")
        macro_examples = random.sample(macro_examples, max_macros)
    
    # Combine all data
    final_data = non_macro_examples + augmented_data + macro_examples
    
    # Shuffle
    random.seed(42)
    random.shuffle(final_data)
    
    print(f"\n✅ Final dataset:")
    print(f"  - Total examples: {len(final_data)}")
    print(f"  - Non-macro: {len(non_macro_examples) + len(augmented_data)}")
    print(f"  - Macro (down-sampled): {len(macro_examples)}")
    print(f"  - Macro ratio: {100*len(macro_examples)/len(final_data):.1f}%")
    
    # Remove _source tags before saving
    for example in final_data:
        if '_source' in example:
            del example['_source']
    
    # Save final dataset
    print(f"\n💾 Saving final dataset to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved {len(final_data)} examples to {output_file}")
    
    return final_data

if __name__ == "__main__":
    build_final_dataset()

