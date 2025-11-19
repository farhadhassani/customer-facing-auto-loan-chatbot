"""
Generate high-quality FAQ-style Q&A pairs through augmentation
Creates paraphrased questions and direct-answer-first responses
"""

import json
import random
from pathlib import Path

# Core FAQ topics with base questions and answers
FAQ_TEMPLATES = {
    'interest_rate': {
        'base_question': "What is the interest rate on my auto loan?",
        'base_answer': (
            "Auto loan interest rates typically range from 3% to 15% APR, depending on your credit history, "
            "loan amount, term length, and the vehicle. Your specific rate is shown in your loan agreement and monthly statements. "
            "If you'd like to see if you qualify for a better rate or discuss refinancing, please contact us with your account details."
        ),
        'paraphrases': [
            "How do you decide my APR on a car loan?",
            "Why is my auto loan interest rate so high?",
            "What interest rate am I paying on my car loan?",
            "How is my auto loan APR calculated?",
            "What determines the interest rate for my vehicle loan?",
            "Can you tell me what APR I'm paying?",
            "What's the interest rate on my loan?",
            "How much interest am I being charged?",
        ]
    },
    'apr_factors': {
        'base_question': "What factors affect my auto loan APR?",
        'base_answer': (
            "Several key factors determine your auto loan APR: your credit score and credit history (most important), "
            "the loan amount and term length, the age and value of the vehicle, current market interest rates, "
            "and your debt-to-income ratio. Generally, higher credit scores and shorter loan terms result in lower APRs. "
            "Your specific APR is calculated when you apply based on these factors."
        ),
        'paraphrases': [
            "What affects my car loan interest rate?",
            "Why did I get a high APR on my auto loan?",
            "What determines my auto loan rate?",
            "How do lenders calculate APR for car loans?",
            "What makes my APR higher or lower?",
            "What factors influence my interest rate?",
            "How is my credit score used to set my APR?",
            "What can I do to get a lower APR?",
        ]
    },
    'refinancing': {
        'base_question': "What is refinancing and when does it make sense?",
        'base_answer': (
            "Refinancing means replacing your current auto loan with a new one, usually to get a lower interest rate, "
            "reduce monthly payments, or change the loan term. It makes sense when interest rates have dropped since you got your loan, "
            "your credit score has improved significantly, or you want to adjust your payment schedule. "
            "The main benefit is potentially saving money on interest or lowering your monthly payment. "
            "Contact us with your current loan details to see if refinancing could benefit you."
        ),
        'paraphrases': [
            "When is refinancing my car loan a good idea?",
            "Should I refinance my auto loan?",
            "What are the benefits of refinancing?",
            "Can I get a lower rate by refinancing?",
            "How does auto loan refinancing work?",
            "When should I consider refinancing?",
            "What's the difference between refinancing and a new loan?",
            "Can refinancing lower my monthly payment?",
        ]
    },
    'application_status': {
        'base_question': "How can I check my loan application status?",
        'base_answer': (
            "You can check your application status online through our portal using your application reference number, "
            "or call our loan department at 1-800-XXX-XXXX. The approval process typically takes 1-3 business days "
            "after you submit a complete application. We'll notify you by email or phone once a decision has been made. "
            "If it's been longer than 3 business days, please contact us and we can provide an update."
        ),
        'paraphrases': [
            "How do I find out if my auto loan was approved?",
            "Where can I check my loan application?",
            "What's the status of my car loan application?",
            "How long does loan approval take?",
            "When will I know if I'm approved?",
            "How can I track my application?",
            "Is there a way to check my loan status online?",
            "What happens after I submit my application?",
        ]
    },
    'payment_trouble': {
        'base_question': "What should I do if I can't make a payment?",
        'base_answer': (
            "If you can't make a payment, contact us immediately at 1-800-XXX-XXXX. We offer several options including "
            "payment deferrals, payment plans, loan modifications, and hardship programs. The sooner you reach out, "
            "the more options we can provide. Late payments can affect your credit score and may result in fees, "
            "but we're here to work with you to find a solution that fits your situation."
        ),
        'paraphrases': [
            "What can I do if I know I'm going to miss a payment?",
            "I'm having trouble making my car payment, what are my options?",
            "What happens if I can't pay my auto loan?",
            "Are there programs if I can't afford my payment?",
            "What should I do if I'm struggling to make payments?",
            "Can I get help if I can't pay my loan?",
            "What options do I have if I can't make a payment?",
            "I'm having financial difficulty, what can I do?",
        ]
    }
}

def generate_faq_augmentation(num_per_topic: int = 15) -> list:
    """Generate augmented FAQ examples"""
    print("📝 Generating FAQ augmentation...\n")
    
    augmented_examples = []
    
    for topic, template in FAQ_TEMPLATES.items():
        print(f"  Processing topic: {topic}")
        
        # Use base question/answer as one example
        augmented_examples.append({
            'question': template['base_question'],
            'answer': template['base_answer'],
            '_source': 'faq_augmented_base'
        })
        
        # Generate paraphrased versions
        paraphrases = template['paraphrases'][:num_per_topic-1]  # -1 because we already added base
        
        for paraphrase in paraphrases:
            # Use the same answer template (it's general enough)
            augmented_examples.append({
                'question': paraphrase,
                'answer': template['base_answer'],
                '_source': 'faq_augmented_paraphrase'
            })
        
        print(f"    Generated {len(paraphrases) + 1} examples for {topic}")
    
    print(f"\n✅ Generated {len(augmented_examples)} FAQ augmentation examples")
    return augmented_examples

if __name__ == "__main__":
    augmented = generate_faq_augmentation(num_per_topic=15)
    
    output_file = "data/training_data_augmented.json"
    print(f"\n💾 Saving augmented data to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(augmented, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved {len(augmented)} augmented examples")

