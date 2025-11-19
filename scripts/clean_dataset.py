"""
Clean and fix misaligned or low-quality training pairs
Rewrites generic macro answers with scenario-specific templates
"""

import json
import re
from pathlib import Path

def is_identity_theft_question(question: str) -> bool:
    """Check if question is about identity theft"""
    question_lower = question.lower()
    identity_theft_keywords = [
        'identity theft', 'fraudulent', 'did not open this account',
        'not my account', 'unauthorized', 'fraud', 'stolen identity',
        'someone opened', 'never applied'
    ]
    return any(keyword in question_lower for keyword in identity_theft_keywords)

def is_identity_theft_answer(answer: str) -> bool:
    """Check if answer addresses identity theft"""
    answer_lower = answer.lower()
    required_keywords = ['identity theft', 'dispute', 'credit bureau', 'ftc', 'fraud alert']
    return any(keyword in answer_lower for keyword in required_keywords)

def generate_identity_theft_answer() -> str:
    """Generate appropriate answer for identity theft questions"""
    return (
        "This sounds like a potential identity theft issue. We recommend taking these steps: "
        "1) File an identity theft report with the FTC at identitytheft.gov, "
        "2) Place fraud alerts with the three major credit bureaus (Equifax, Experian, TransUnion), "
        "3) Contact us immediately to dispute the account in writing with documentation, "
        "4) File a police report if you have evidence of fraud. "
        "We take identity theft seriously and will investigate any disputed accounts. "
        "Please contact our fraud department at 1-800-XXX-XXXX with your identity theft report number."
    )

def generate_scenario_specific_answer(question: str) -> str:
    """Generate scenario-specific answer based on question content"""
    question_lower = question.lower()
    
    # Repossession
    if 'repossession' in question_lower or 'repossessed' in question_lower:
        return (
            "If your vehicle has been repossessed or is at risk of repossession, here's what you need to know: "
            "Lenders must provide proper notice before repossession (requirements vary by state). "
            "After repossession, the vehicle is typically sold at auction, and you may still owe a 'deficiency balance' "
            "if the sale price doesn't cover the loan amount plus fees. You have rights including: "
            "1) Requesting an accounting of the sale, 2) Redeeming the vehicle before sale (pay full balance), "
            "3) Challenging the repossession if proper notice wasn't given. "
            "Contact us immediately at 1-800-XXX-XXXX to discuss your situation and explore options. "
            "You may also want to consult with a legal aid organization or consumer protection attorney."
        )
    
    # Overpayment, refund, gap insurance, warranty
    if any(kw in question_lower for kw in ['overpayment', 'refund', 'gap insurance', 'warranty', 'cash reduction', 'rebate']):
        return (
            "If you made an overpayment or are due a refund from gap insurance, warranty, or other products, "
            "here's how it should be handled: Overpayments should be applied to your loan principal or refunded to you. "
            "Gap insurance and warranty refunds should be applied to your loan balance when the policy is cancelled. "
            "To resolve this, you'll need to: 1) Request an accounting statement showing all payments and credits, "
            "2) Provide documentation of any overpayments or refunds you're expecting, "
            "3) Contact our customer service at 1-800-XXX-XXXX with your account number and details. "
            "We'll review your account and ensure all credits are properly applied."
        )
    
    # Interest rate, APR, high rates
    if any(kw in question_lower for kw in ['interest rate', 'apr', '19.02', 'high rate', 'rate is too high']):
        return (
            "If you're concerned about a high interest rate or APR on your auto loan, here are your options: "
            "1) Review your original loan contract to understand how your rate was determined (credit score, loan term, vehicle age all factor in), "
            "2) Check if you qualify for refinancing at a lower rate (especially if your credit has improved), "
            "3) File a complaint with the CFPB if you believe the rate violates state usury laws or was misrepresented, "
            "4) Contact us at 1-800-XXX-XXXX to discuss your rate and see if refinancing or modification options are available. "
            "Rates above 15-20% APR are considered high, and you may have options to reduce your rate or refinance."
        )
    
    # Extensions, deferment, maturity date
    if any(kw in question_lower for kw in ['extension', 'deferment', 'maturity date', 'extended term', 'payment deferral']):
        return (
            "Loan extensions and deferments can affect your loan in several ways: "
            "Extensions typically add months to your loan term, which means you'll pay more interest over time even if monthly payments stay the same. "
            "Deferments may allow you to skip payments temporarily, but interest usually continues to accrue. "
            "To understand your specific situation: 1) Request a payoff breakdown showing current balance, accrued interest, and remaining term, "
            "2) Ask for a written explanation of how any extensions affected your loan terms, "
            "3) Contact us at 1-800-XXX-XXXX to discuss your loan details and explore options. "
            "We can provide a complete breakdown of how extensions have impacted your loan balance and maturity date."
        )
    
    # Payment issues, can't pay, hardship
    if any(kw in question_lower for kw in ["can't pay", "can't make payment", "trouble making payment", "hardship", "financial difficulty"]):
        return (
            "If you're having trouble making payments, contact us immediately at 1-800-XXX-XXXX. "
            "We offer several options: payment deferrals (skip payments temporarily), payment plans (lower monthly amount), "
            "loan modifications (extend term or adjust rate), and hardship programs. "
            "The sooner you reach out, the more options we can provide. Late payments can affect your credit score and may result in fees, "
            "but we're here to work with you to find a solution. Have your account number and details about your financial situation ready when you call."
        )
    
    # Default: return None to indicate no specific template matched
    return None

def clean_dataset(input_file: str = "data/training_data_tagged.json", 
                  output_file: str = "data/training_data_cleaned.json"):
    """Clean and fix training examples"""
    print(f"📥 Loading tagged dataset from {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"✅ Loaded {len(data)} examples\n")
    
    cleaned_data = []
    stats = {
        'dropped': 0,
        'identity_theft_fixed': 0,
        'scenario_rewritten': 0,
        'macro_rewritten': 0,
        'kept_unchanged': 0,
    }
    
    print("🔄 Cleaning examples...\n")
    
    for i, example in enumerate(data):
        question = example.get('question', '')
        answer = example.get('answer', '')
        tags = example.get('_tags', [])
        
        modified = False
        new_answer = answer
        
        # (A) Fix identity theft misalignments
        if is_identity_theft_question(question):
            if not is_identity_theft_answer(answer):
                new_answer = generate_identity_theft_answer()
                stats['identity_theft_fixed'] += 1
                modified = True
                print(f"  ✓ Fixed identity theft example {i+1}")
        
        # (B) Fix CFPB long + macro_answer examples
        elif 'cfpb_long' in tags and 'macro_answer' in tags:
            scenario_answer = generate_scenario_specific_answer(question)
            if scenario_answer:
                new_answer = scenario_answer
                stats['scenario_rewritten'] += 1
                modified = True
                print(f"  ✓ Rewrote scenario-specific answer for example {i+1}")
        
        # (C) Fix generic macro-only answers with vague questions
        elif 'macro_answer' in tags:
            # Check if question is vague/meta
            question_lower = question.lower()
            is_vague = any(phrase in question_lower for phrase in [
                'question about', 'help with', 'information about', 'tell me about'
            ]) and len(question) < 100
            
            if is_vague:
                # Try to generate scenario-specific answer
                scenario_answer = generate_scenario_specific_answer(question)
                if scenario_answer:
                    new_answer = scenario_answer
                    stats['macro_rewritten'] += 1
                    modified = True
                else:
                    # Drop vague + macro combinations
                    stats['dropped'] += 1
                    print(f"  ✗ Dropped vague+macro example {i+1}")
                    continue
        
        # Create cleaned example (remove _tags before saving)
        cleaned_example = {
            'question': question,
            'answer': new_answer
        }
        
        if modified:
            cleaned_data.append(cleaned_example)
        else:
            cleaned_data.append(cleaned_example)
            stats['kept_unchanged'] += 1
    
    # Print summary
    print(f"\n{'='*80}")
    print("CLEANING SUMMARY")
    print("="*80)
    print(f"Total processed: {len(data)}")
    print(f"  - Identity theft fixed: {stats['identity_theft_fixed']}")
    print(f"  - Scenario rewritten: {stats['scenario_rewritten']}")
    print(f"  - Macro rewritten: {stats['macro_rewritten']}")
    print(f"  - Dropped: {stats['dropped']}")
    print(f"  - Kept unchanged: {stats['kept_unchanged']}")
    print(f"\nFinal dataset size: {len(cleaned_data)} examples")
    
    # Save cleaned data
    print(f"\n💾 Saving cleaned dataset to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved {len(cleaned_data)} cleaned examples")
    
    return cleaned_data

if __name__ == "__main__":
    clean_dataset()

