"""
Analyze and tag existing training examples
Identifies FAQ-style, CFPB-style, and macro-answer patterns
"""

import json
import re
from pathlib import Path
from collections import Counter

def is_faq_short(question: str) -> bool:
    """Check if question is short, direct FAQ-style"""
    # Not starting with "Question about vehicle loan or lease -"
    if question.startswith("Question about vehicle loan or lease -"):
        return False
    
    # Short and direct (less than 150 chars, typically 1-2 sentences)
    if len(question) > 150:
        return False
    
    # Not a long complaint (no explicit dollar amounts, dates, statutes)
    has_dollar = bool(re.search(r'\$[\d,]+', question))
    has_date = bool(re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', question))
    has_statute = bool(re.search(r'FCRA|FDCPA|UCC|§|section \d+', question, re.IGNORECASE))
    
    if has_dollar or has_date or has_statute:
        return False
    
    return True

def is_cfpb_long(question: str) -> bool:
    """Check if question is long CFPB-style complaint"""
    # Starts with "Question about vehicle loan or lease -"
    if question.startswith("Question about vehicle loan or lease -"):
        return True
    
    # Long multi-sentence complaint with explicit details
    if len(question) > 200:
        has_dollar = bool(re.search(r'\$[\d,]+', question))
        has_date = bool(re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', question))
        has_statute = bool(re.search(r'FCRA|FDCPA|UCC|§|section \d+', question, re.IGNORECASE))
        
        if has_dollar or has_date or has_statute:
            return True
    
    return False

def is_macro_answer(answer: str) -> bool:
    """Check if answer is a generic boilerplate macro"""
    answer_lower = answer.lower()
    
    # Common macro patterns
    macro_patterns = [
        "your payment amount and due date are specified in your loan agreement",
        "we understand that financial situations can change, and we're here to help",
        "you can reach our customer service team by phone at 1-800-xxx-xxxx",
        "i can help you with questions about your auto loan, including interest rates",
        "auto loan interest rates typically range from 3% to 15% apr",
        "thank you for contacting us about your auto loan",
        "we take your concerns seriously and want to help resolve this matter",
        "please contact our customer service team",
        "to better assist you, please provide your account information",
    ]
    
    # Check if answer starts with or heavily contains a macro pattern
    for pattern in macro_patterns:
        if pattern in answer_lower:
            # If it's mostly just the macro (less than 50% unique content), tag it
            if len(answer) < 300:  # Short answers are more likely to be pure macros
                return True
            # For longer answers, check if macro is in first 100 chars
            if pattern in answer_lower[:100]:
                return True
    
    return False

def analyze_dataset(input_file: str = "data/training_data.json"):
    """Analyze and tag all examples in the dataset"""
    print(f"📊 Loading dataset from {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"✅ Loaded {len(data)} examples\n")
    
    # Tag each example
    tagged_data = []
    tag_counts = Counter()
    overlap_counts = {
        'cfpb_long+macro_answer': 0,
        'faq_short+macro_answer': 0,
    }
    
    for example in data:
        question = example.get('question', '')
        answer = example.get('answer', '')
        
        tags = []
        
        # Determine tags
        if is_faq_short(question):
            tags.append('faq_short')
            tag_counts['faq_short'] += 1
        
        if is_cfpb_long(question):
            tags.append('cfpb_long')
            tag_counts['cfpb_long'] += 1
        
        if is_macro_answer(answer):
            tags.append('macro_answer')
            tag_counts['macro_answer'] += 1
        
        # Track overlaps
        if 'cfpb_long' in tags and 'macro_answer' in tags:
            overlap_counts['cfpb_long+macro_answer'] += 1
        
        if 'faq_short' in tags and 'macro_answer' in tags:
            overlap_counts['faq_short+macro_answer'] += 1
        
        # Add tags to example (in memory only)
        example['_tags'] = tags
        tagged_data.append(example)
    
    # Print summary
    print("="*80)
    print("DATASET ANALYSIS SUMMARY")
    print("="*80)
    print(f"\nTotal examples: {len(data)}")
    print(f"\nTag counts:")
    print(f"  - faq_short: {tag_counts['faq_short']} ({100*tag_counts['faq_short']/len(data):.1f}%)")
    print(f"  - cfpb_long: {tag_counts['cfpb_long']} ({100*tag_counts['cfpb_long']/len(data):.1f}%)")
    print(f"  - macro_answer: {tag_counts['macro_answer']} ({100*tag_counts['macro_answer']/len(data):.1f}%)")
    
    print(f"\nOverlaps:")
    print(f"  - cfpb_long + macro_answer: {overlap_counts['cfpb_long+macro_answer']} ({100*overlap_counts['cfpb_long+macro_answer']/len(data):.1f}%)")
    print(f"  - faq_short + macro_answer: {overlap_counts['faq_short+macro_answer']} ({100*overlap_counts['faq_short+macro_answer']/len(data):.1f}%)")
    
    # Show examples of each type
    print(f"\n{'='*80}")
    print("SAMPLE EXAMPLES BY TAG")
    print("="*80)
    
    # FAQ short examples
    faq_examples = [ex for ex in tagged_data if 'faq_short' in ex['_tags'] and 'macro_answer' not in ex['_tags']][:3]
    if faq_examples:
        print("\n✅ High-quality FAQ examples (faq_short, NOT macro_answer):")
        for i, ex in enumerate(faq_examples, 1):
            print(f"\n  Example {i}:")
            print(f"    Q: {ex['question'][:120]}...")
            print(f"    A: {ex['answer'][:120]}...")
    
    # CFPB long + macro examples
    cfpb_macro_examples = [ex for ex in tagged_data if 'cfpb_long' in ex['_tags'] and 'macro_answer' in ex['_tags']][:3]
    if cfpb_macro_examples:
        print("\n⚠️  CFPB long + macro examples (needs improvement):")
        for i, ex in enumerate(cfpb_macro_examples, 1):
            print(f"\n  Example {i}:")
            print(f"    Q: {ex['question'][:120]}...")
            print(f"    A: {ex['answer'][:120]}...")
    
    # Untagged examples
    untagged = [ex for ex in tagged_data if not ex['_tags']]
    if untagged:
        print(f"\n❓ Untagged examples: {len(untagged)}")
    
    return tagged_data

if __name__ == "__main__":
    tagged_data = analyze_dataset()
    
    # Save tagged data (with tags) for next step
    output_file = "data/training_data_tagged.json"
    print(f"\n💾 Saving tagged data to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(tagged_data, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved {len(tagged_data)} tagged examples")

