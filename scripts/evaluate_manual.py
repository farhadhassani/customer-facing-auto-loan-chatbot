"""
Evaluate model on manual eval set and score responses
"""

import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

SYSTEM_MESSAGE = (
    "You are an auto loan specialist. "
    "First, provide a direct, concrete answer to the question. "
    "Then, if helpful, add empathy and extra explanation. "
    "You ONLY answer questions related to auto loans, vehicle financing, monthly payments, APR, and related topics. "
    "You never talk about your own car or personal life."
)

def load_model(model_path: str = "models/auto_loan_chatbot"):
    """Load the fine-tuned model"""
    print(f"📥 Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    print(f"✅ Model loaded on {device}")
    return model, tokenizer, device

def generate_response(model, tokenizer, device, question: str) -> str:
    """Generate response to question"""
    prompt = f"System: {SYSTEM_MESSAGE}\n\nQuestion: {question}\nAnswer:"
    
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True,
        padding=True
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            inputs['input_ids'],
            attention_mask=inputs.get('attention_mask'),
            max_new_tokens=128,
            num_return_sequences=1,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            no_repeat_ngram_size=3,
            repetition_penalty=1.2,
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = response.split("Answer:")[-1].strip() if "Answer:" in response else response
    
    return answer

def evaluate_manual(eval_file: str = "data/eval_manual.json", 
                    model_path: str = "models/auto_loan_chatbot",
                    output_file: str = "results/manual_eval_results.json"):
    """Evaluate model on manual eval set"""
    print("="*80)
    print("MANUAL EVALUATION")
    print("="*80)
    
    # Load eval set
    with open(eval_file, 'r', encoding='utf-8') as f:
        eval_data = json.load(f)
    
    print(f"\n📊 Loaded {len(eval_data)} eval examples\n")
    
    # Load model
    model, tokenizer, device = load_model(model_path)
    
    # Evaluate each example
    results = []
    scores = []
    
    print("🔄 Evaluating model responses...\n")
    
    for i, example in enumerate(eval_data, 1):
        question = example['question']
        ideal_answer = example.get('ideal_answer', '')
        category = example.get('category', '')
        
        print(f"  [{i}/{len(eval_data)}] {question[:60]}...")
        
        # Generate response
        response = generate_response(model, tokenizer, device, question)
        
        # For now, auto-score based on heuristics (manual review recommended)
        score = auto_score_response(question, response, ideal_answer)
        scores.append(score)
        
        result = {
            'question': question,
            'ideal_answer': ideal_answer,
            'model_response': response,
            'category': category,
            'auto_score': score,
            'needs_manual_review': True  # Always flag for manual review
        }
        results.append(result)
        
        print(f"    Auto-score: {score}/3")
    
    # Calculate statistics
    avg_score = sum(scores) / len(scores) if scores else 0
    score_dist = {0: scores.count(0), 1: scores.count(1), 2: scores.count(2), 3: scores.count(3)}
    
    print(f"\n{'='*80}")
    print("EVALUATION SUMMARY")
    print("="*80)
    print(f"Average score: {avg_score:.2f}/3.0")
    print(f"\nScore distribution:")
    print(f"  0 (off-topic): {score_dist[0]}")
    print(f"  1 (generic/not helpful): {score_dist[1]}")
    print(f"  2 (partially helpful): {score_dist[2]}")
    print(f"  3 (fully helpful): {score_dist[3]}")
    
    # Save results
    Path("results").mkdir(exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'summary': {
                'average_score': avg_score,
                'score_distribution': score_dist,
                'total_examples': len(eval_data)
            },
            'results': results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Results saved to {output_file}")
    print("\n⚠️  Note: Auto-scoring is approximate. Please review results manually for accuracy.")
    
    return results

def auto_score_response(question: str, response: str, ideal_answer: str) -> int:
    """Auto-score response (heuristic-based, manual review recommended)"""
    response_lower = response.lower()
    question_lower = question.lower()
    
    # Check for off-topic (score 0)
    off_topic_phrases = ["i don't have a car", "i don't own", "i'm not sure", "i have no idea"]
    if any(phrase in response_lower for phrase in off_topic_phrases):
        return 0
    
    # Check for generic boilerplate (score 1)
    generic_phrases = [
        "thank you for contacting", "we understand your concern",
        "please contact our customer service", "i can help you with questions"
    ]
    if any(phrase in response_lower for phrase in generic_phrases) and len(response) < 100:
        return 1
    
    # Check if response addresses the question (score 2-3)
    # Simple heuristic: if response contains key terms from question
    question_keywords = set(question_lower.split())
    response_keywords = set(response_lower.split())
    overlap = len(question_keywords & response_keywords) / max(len(question_keywords), 1)
    
    if overlap > 0.3 and len(response) > 50:
        # Check if it's specific (score 3) vs generic (score 2)
        if len(response) > 100 and not any(phrase in response_lower for phrase in generic_phrases):
            return 3
        return 2
    
    return 1

if __name__ == "__main__":
    import sys
    model_path = sys.argv[1] if len(sys.argv) > 1 else "models/auto_loan_chatbot"
    evaluate_manual(model_path=model_path)

