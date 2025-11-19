"""
Data Preprocessing Pipeline for CFPB Auto Loan Complaints
Cleans, de-identifies, and prepares complaint narratives for LLM fine-tuning
"""

import pandas as pd
import re
import json
from pathlib import Path
from typing import List, Tuple, Dict

class ComplaintPreprocessor:
    """Preprocesses CFPB complaint data for LLM training"""
    
    def __init__(self):
        self.pii_patterns = [
            # SSN patterns
            (r'\b\d{3}-\d{2}-\d{4}\b', '[SSN]'),
            (r'\b\d{3}\.\d{2}\.\d{4}\b', '[SSN]'),
            (r'\b\d{9}\b', '[SSN]'),  # 9 consecutive digits (potential SSN)
            
            # Credit card numbers (16 digits, various formats)
            (r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', '[CREDIT_CARD]'),
            (r'\b\d{13,19}\b', '[CARD_NUMBER]'),  # Generic card numbers
            
            # Account numbers (10+ digits, but not phone/SSN)
            (r'\b\d{10,}\b', '[ACCOUNT_NUMBER]'),
            
            # Email addresses
            (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]'),
            
            # Phone numbers
            (r'\b\d{3}-\d{3}-\d{4}\b', '[PHONE]'),
            (r'\b\(\d{3}\)\s?\d{3}-\d{4}\b', '[PHONE]'),
            (r'\b\d{3}\.\d{3}\.\d{4}\b', '[PHONE]'),
            (r'\b\d{10}\b', '[PHONE]'),  # 10 digits (US phone)
            
            # Bank routing numbers (9 digits)
            (r'\b\d{9}\b', '[ROUTING_NUMBER]'),
            
            # Dates that might be birth dates (MM/DD/YYYY, YYYY-MM-DD)
            (r'\b(0[1-9]|1[0-2])/(0[1-9]|[12][0-9]|3[01])/\d{4}\b', '[DATE]'),
            (r'\b\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])\b', '[DATE]'),
        ]
    
    def deidentify_text(self, text: str) -> str:
        """Remove or mask personally identifiable information"""
        if pd.isna(text):
            return ""
        
        text = str(text)
        for pattern, replacement in self.pii_patterns:
            text = re.sub(pattern, replacement, text)
        
        return text
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if pd.isna(text):
            return ""
        
        text = str(text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?;:\-()\']', ' ', text)
        # Trim
        text = text.strip()
        
        return text
    
    def create_qa_pairs(self, row: Dict) -> List[Tuple[str, str]]:
        """
        Create question-answer pairs from complaint data
        Uses consumer narrative as question and company response as answer
        """
        qa_pairs = []
        
        # Consumer narrative (question)
        consumer_narrative = self.clean_text(
            self.deidentify_text(row.get('Consumer complaint narrative', ''))
        )
        
        # Company response (answer)
        company_response = self.clean_text(
            self.deidentify_text(row.get('Company response to consumer', ''))
        )
        
        # Product/Issue context
        product = str(row.get('Product', 'auto loan')).lower()
        issue = str(row.get('Issue', '')).lower()
        
        # Create contextual question
        if consumer_narrative:
            if issue:
                question = f"Question about {product} - {issue}: {consumer_narrative}"
            else:
                question = f"Question about {product}: {consumer_narrative}"
            
            # Filter out low-quality company responses
            # These are generic CFPB response categories, not actual helpful answers
            low_quality_responses = [
                'closed with explanation',
                'closed with reason',
                'closed',
                'untimely response',
                'in progress',
                'closed with monetary relief',
                'closed with non-monetary relief',
                'closed with relief',
            ]
            
            company_response_lower = company_response.lower() if company_response else ""
            
            # Check if company response is a low-quality generic response
            is_low_quality = any(
                low_quality in company_response_lower 
                for low_quality in low_quality_responses
            ) and len(company_response) < 100  # Short generic responses
            
            # Use company response only if it's substantial and not generic
            # Relaxed criteria: accept shorter responses to get more training data
            if company_response and len(company_response) > 20 and not is_low_quality:
                answer = company_response
            else:
                # Generate a helpful response based on issue type
                answer = self._generate_default_response(issue, product, consumer_narrative)
            
            # Additional quality checks (further relaxed to maximize training data)
            # Reduced minimum lengths to capture more realistic conversations
            if len(question) > 10 and len(answer) > 15:  # Further reduced minimum lengths
                # Filter out very repetitive answers (very relaxed)
                words = answer.split()
                if len(set(words)) >= 2:  # At least 2 unique words (reduced from 3)
                    qa_pairs.append((question, answer))
        
        return qa_pairs
    
    def _generate_default_response(self, issue: str, product: str, question_context: str = "") -> str:
        """
        Generate a default helpful response when company response is missing or low-quality.
        Format: Direct answer first, then empathy and additional info.
        """
        issue_lower = issue.lower() if issue else ""
        question_lower = question_context.lower() if question_context else ""
        
        # Combine issue and question context for better matching
        combined_context = f"{issue_lower} {question_lower}"
        
        # Pattern: Direct answer first, then empathy/clarification
        if 'payment' in combined_context or 'billing' in combined_context or 'due' in combined_context or 'trouble making payment' in combined_context:
            return "Your payment amount and due date are specified in your loan agreement, which you can view in your online account or monthly statement. If you're having trouble making a payment, we offer several options including payment deferrals, payment plans, and loan modifications. We understand that financial situations can change, and we're here to help. Please contact our customer service team at 1-800-XXX-XXXX with your account information to discuss what options may be available for your situation."
        
        elif 'interest' in combined_context or 'rate' in combined_context or 'apr' in combined_context:
            return "Auto loan interest rates typically range from 3% to 15% APR, depending on several key factors: your credit history and credit score, the loan amount and term length, the age and value of the vehicle, and current market rates. Your specific rate is determined when you apply based on these factors. If you'd like to see if you qualify for a better rate or discuss refinancing options, please contact us with your account details or loan application number."
        
        elif 'application' in combined_context or 'approval' in combined_context or 'apply' in combined_context or 'application status' in combined_context:
            return "The auto loan approval process typically takes 1-3 business days after you submit your complete application. We review each application based on credit history, income, debt-to-income ratio, employment status, and the vehicle details. You can check your application status online through our portal using your application reference number, or contact our loan department at 1-800-XXX-XXXX. We'll notify you by email or phone once a decision has been made."
        
        elif 'refinanc' in combined_context or 'refinance' in combined_context:
            return "Refinancing your auto loan means replacing your current loan with a new one, typically to get a lower interest rate, reduce monthly payments, or change the loan term. Refinancing makes sense when interest rates have dropped, your credit score has improved, or you want to adjust your payment schedule. The main difference from a new loan is that you're modifying an existing loan rather than financing a new vehicle purchase. To see if refinancing could benefit you, contact our loan modification department with your current loan details and we can discuss available options."
        
        elif 'communication' in combined_context or 'contact' in combined_context or 'reach' in combined_context:
            return "You can reach our customer service team by phone at 1-800-XXX-XXXX Monday through Friday 8am-8pm EST, or through our online portal available 24/7. We apologize for any communication issues you've experienced and are committed to providing excellent customer service. If you've had trouble reaching us, please try our online chat feature or email support, and we'll ensure your concerns are addressed promptly."
        
        elif 'modification' in combined_context or 'change' in combined_context:
            return "Loan modifications can include payment deferrals, term extensions, interest rate adjustments, or refinancing options. These are available when you're experiencing financial hardship or want to adjust your payment schedule. To discuss what modification options may be available for your situation, contact our loan modification department with your account information and details about your circumstances. We understand that financial situations can change, and we're here to work with you."
        
        elif 'default' in combined_context or 'late' in combined_context or 'delinquent' in combined_context or 'miss' in combined_context:
            return "If you miss a payment or are at risk of missing one, contact us immediately. We offer hardship programs and payment assistance options, and the sooner you reach out, the more options we can provide. Late payments can affect your credit score and may result in fees, but we can work with you to find a solution. Please call our customer service team at 1-800-XXX-XXXX to discuss your situation and explore available assistance programs."
        
        else:
            return "I can help you with questions about your auto loan, including interest rates, payments, applications, refinancing, and loan management. To provide the most accurate information, please share your specific question or concern. You can also access your account information online or contact our customer service team at 1-800-XXX-XXXX for personalized assistance."
    
    def _add_explicit_examples(self) -> List[Tuple[str, str]]:
        """
        Add explicit training examples for common questions to ensure direct, specific answers.
        These examples follow the pattern: direct answer first, then empathy/clarification.
        """
        explicit_examples = [
            (
                "What is the interest rate on my auto loan?",
                "Auto loan interest rates typically range from 3% to 15% APR, depending on your credit history, loan amount, term length, and the vehicle. Your specific rate is shown in your loan agreement and monthly statements. If you'd like to see if you qualify for a better rate or discuss refinancing, please contact us with your account details."
            ),
            (
                "What factors affect my auto loan APR?",
                "Several key factors determine your auto loan APR: your credit score and credit history (most important), the loan amount and term length, the age and value of the vehicle, current market interest rates, and your debt-to-income ratio. Generally, higher credit scores and shorter loan terms result in lower APRs. Your specific APR is calculated when you apply based on these factors."
            ),
            (
                "What is refinancing and when does it make sense?",
                "Refinancing means replacing your current auto loan with a new one, usually to get a lower interest rate, reduce monthly payments, or change the loan term. It makes sense when interest rates have dropped since you got your loan, your credit score has improved significantly, or you want to adjust your payment schedule. The main benefit is potentially saving money on interest or lowering your monthly payment. Contact us with your current loan details to see if refinancing could benefit you."
            ),
            (
                "How can I check my loan application status?",
                "You can check your application status online through our portal using your application reference number, or call our loan department at 1-800-XXX-XXXX. The approval process typically takes 1-3 business days after you submit a complete application. We'll notify you by email or phone once a decision has been made. If it's been longer than 3 business days, please contact us and we can provide an update."
            ),
            (
                "What should I do if I can't make a payment?",
                "If you can't make a payment, contact us immediately at 1-800-XXX-XXXX. We offer several options including payment deferrals, payment plans, loan modifications, and hardship programs. The sooner you reach out, the more options we can provide. Late payments can affect your credit score and may result in fees, but we're here to work with you to find a solution that fits your situation."
            ),
        ]
        return explicit_examples
    
    def process_complaints_file(self, input_file: str, output_file: str, max_samples: int = 20000):
        """
        Process complaints CSV and create training dataset
        
        Args:
            input_file: Path to input CSV file
            output_file: Path to output JSON file for training
            max_samples: Maximum number of samples to process (default: 20000)
        """
        print(f"📥 Loading data from {input_file}...")
        df = pd.read_csv(input_file, low_memory=False)
        print(f"✅ Raw data loaded: {len(df)} total complaints")
        
        # Filter for auto/vehicle loans if Product column exists
        initial_count = len(df)
        if 'Product' in df.columns:
            # Expanded keyword matching: auto loan, vehicle loan, car loan, vehicle financing, etc.
            # Also include related terms: APR, lease, refinance, financing
            product_filter = (
                df['Product'].str.contains(
                    'auto loan|vehicle loan|car loan|vehicle lease|vehicle financing|'
                    'auto financing|car financing|automobile loan|automobile financing',
                    case=False, na=False
                )
            )
            df = df[product_filter]
            print(f"📊 After product filter (auto/vehicle loans): {len(df)} complaints")
            
            # If we still have very few, expand to include banking/credit as fallback
            if len(df) < 2000:
                print(f"⚠️ Only {len(df)} auto/vehicle loan complaints found.")
                print("   Expanding to include banking/credit card complaints as fallback...")
                df_fallback = pd.read_csv(input_file, low_memory=False)
                banking_filter = df_fallback['Product'].str.contains(
                    'bank account|checking|savings|credit card|personal loan',
                    case=False, na=False
                )
                df_banking = df_fallback[banking_filter].head(max_samples // 2)
                df = pd.concat([df, df_banking], ignore_index=True)
                print(f"📊 After fallback expansion: {len(df)} total complaints")
            
            if len(df) == 0:
                print("⚠️ Warning: No relevant complaints found!")
                print("   Checking available product types...")
                # Get original df to check products (before filtering)
                df_orig = pd.read_csv(input_file, low_memory=False, nrows=10000)
                product_counts = df_orig['Product'].value_counts().head(10)
                print(f"   Top products in data: {dict(product_counts)}")
        
        # Apply max_samples limit
        if max_samples and len(df) > max_samples:
            df = df.head(max_samples)
            print(f"📊 After max_samples limit ({max_samples}): {len(df)} complaints")
        
        # Add explicit examples for common questions first
        print(f"\n📝 Adding explicit examples for common questions...")
        explicit_examples = self._add_explicit_examples()
        print(f"   Added {len(explicit_examples)} explicit examples")
        
        # Process each complaint and track filtering stages
        qa_pairs = []
        filtered_by_length = 0
        filtered_by_quality = 0
        
        # Add explicit examples to the dataset
        for question, answer in explicit_examples:
            qa_pairs.append((question, answer))
        
        print(f"\n🔄 Processing {len(df)} complaints to generate Q&A pairs...")
        for idx, row in df.iterrows():
            pairs = self.create_qa_pairs(row.to_dict())
            
            # Track filtering
            if len(pairs) == 0:
                # Check why it was filtered
                narrative = str(row.get('Consumer complaint narrative', ''))
                response = str(row.get('Company response to consumer', ''))
                if len(narrative) <= 15 or len(response) <= 20:
                    filtered_by_length += 1
                else:
                    filtered_by_quality += 1
            
            qa_pairs.extend(pairs)
            
            if (idx + 1) % 500 == 0:
                print(f"   Processed {idx + 1}/{len(df)} complaints, generated {len(qa_pairs)} QA pairs so far...")
        
        print(f"\n📊 Filtering statistics:")
        print(f"   - Complaints processed: {len(df)}")
        print(f"   - QA pairs generated: {len(qa_pairs)}")
        print(f"   - Filtered by length: {filtered_by_length}")
        print(f"   - Filtered by quality: {filtered_by_quality}")
        
        # Save as JSON for training
        training_data = [
            {"question": q, "answer": a}
            for q, a in qa_pairs
        ]
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Saved {len(training_data)} QA pairs to {output_file}")
        print(f"📈 Final training examples: {len(training_data)}")
        
        if len(training_data) < 3000:
            print(f"\n⚠️ WARNING: Only {len(training_data)} training examples!")
            print("   Recommended: At least 3,000-5,000 examples for good model performance.")
            print("   Consider:")
            print("   - Increasing max_samples further")
            print("   - Relaxing quality filters")
            print("   - Checking data quality")
        elif len(training_data) >= 3000:
            print(f"✅ Good! Generated {len(training_data)} training examples (target: 3,000-5,000+)")
        
        return training_data

def main():
    """Main preprocessing pipeline"""
    data_dir = Path("data")
    input_file = data_dir / "complaints.csv"
    
    if not input_file.exists():
        print(f"Error: {input_file} not found")
        print("Please run data_downloader.py first or place complaints.csv in data/ directory")
        return
    
    preprocessor = ComplaintPreprocessor()
    output_file = data_dir / "training_data.json"
    
    # Process complaints with increased max_samples for better training data
    preprocessor.process_complaints_file(
        str(input_file),
        str(output_file),
        max_samples=20000  # Increased from 5000 to generate more training examples
    )

if __name__ == "__main__":
    main()

