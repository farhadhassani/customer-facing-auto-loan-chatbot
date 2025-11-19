"""
Flask Web Application for Auto Loan Chatbot
Deployable customer-facing chatbot interface with RAG and Memory
"""

from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
from flask_session import Session
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path
import os
import logging
import time
from typing import Tuple, List, Dict
import secrets

# Import RAG Engine
from src.rag_engine import RAGEngine

# Try to import PEFT for LoRA support
try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)  # Set a secret key for sessions
app.config['SESSION_TYPE'] = 'filesystem'
Session(app)
CORS(app)

# Configuration
MAX_INPUT_LENGTH = 500
MAX_RESPONSE_LENGTH = 200
MAX_HISTORY_TURNS = 3  # Number of conversation turns to keep in context

# Global objects
model = None
tokenizer = None
model_loaded = False
rag_engine = None

def load_resources():
    """Load model and RAG engine"""
    global model, tokenizer, model_loaded, rag_engine
    
    # Load RAG Engine
    logger.info("Initializing RAG Engine...")
    rag_engine = RAGEngine(knowledge_base_path="data/knowledge_base.json")
    
    if model_loaded:
        return
    
    model_path = Path("models/auto_loan_chatbot")
    
    # Check for LoRA adapter model
    adapter_config_path = model_path / "adapter_config.json"
    adapter_model_path = model_path / "adapter_model.safetensors"
    
    if adapter_config_path.exists() and adapter_model_path.exists():
        if not PEFT_AVAILABLE:
            raise ImportError("LoRA model detected but PEFT is not installed.")
        
        logger.info(f"📥 Loading LoRA adapter model from {model_path}")
        
        import json
        with open(adapter_config_path, 'r') as f:
            adapter_config = json.load(f)
        base_model_name = adapter_config.get('base_model_name_or_path', 'microsoft/DialoGPT-medium')
        
        logger.info(f"   Base model: {base_model_name}")
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        model = PeftModel.from_pretrained(base_model, str(model_path))
        model = model.merge_and_unload()
        logger.info(f"✅ LoRA model loaded and merged successfully!")
        
    elif model_path.exists() and (model_path / "pytorch_model.bin").exists():
        logger.info(f"📥 Loading full fine-tuned model from {model_path}")
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        logger.info(f"✅ Full model loaded successfully!")
        
    else:
        logger.warning("⚠️ Fine-tuned model not found. Using base DialoGPT-medium model.")
        tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
        model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")
    
    if not hasattr(model, 'hf_device_map'):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
    
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model_loaded = True
    logger.info("✅ Model ready for inference!")

def validate_input(user_question: str) -> Tuple[bool, str]:
    if not user_question or not isinstance(user_question, str):
        return False, "Input must be a non-empty string"
    if len(user_question.strip()) == 0:
        return False, "Input cannot be empty"
    if len(user_question) > MAX_INPUT_LENGTH:
        return False, f"Input too long (max {MAX_INPUT_LENGTH} characters)"
    return True, ""

SYSTEM_MESSAGE = (
    "You are an auto loan specialist. "
    "First, provide a direct, concrete answer to the question. "
    "Then, if helpful, add empathy and extra explanation. "
    "You ONLY answer questions related to auto loans, vehicle financing, monthly payments, APR, and related topics. "
    "You never talk about your own car or personal life."
)

def format_history(history: List[Dict[str, str]]) -> str:
    """Format conversation history for the model"""
    formatted = ""
    for turn in history[-MAX_HISTORY_TURNS:]:
        formatted += f"Question: {turn['user']}\nAnswer: {turn['bot']}\n\n"
    return formatted

def generate_response(user_question: str, history: List[Dict[str, str]]) -> str:
    global model, tokenizer, rag_engine
    
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    if 'history' not in session:
        session['history'] = []
        
    try:
        if not request.is_json:
            return jsonify({'error': 'Request must be JSON', 'status': 'error'}), 400
            
        data = request.json
        user_message = data.get('message', '')
        
        is_valid, error_msg = validate_input(user_message)
        if not is_valid:
            return jsonify({'error': error_msg, 'status': 'error'}), 400
            
        # Generate response using history
        response = generate_response(user_message, session['history'])
        
        # Update history
        session['history'].append({'user': user_message, 'bot': response})
        session.modified = True
        
        return jsonify({
            'response': response,
            'status': 'success'
        })
        
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}", exc_info=True)
        return jsonify({'error': 'Internal error', 'status': 'error'}), 500

@app.route('/clear_chat', methods=['POST'])
def clear_chat():
    session['history'] = []
    return jsonify({'status': 'success'})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'rag_ready': rag_engine.is_ready if rag_engine else False
    })

if __name__ == '__main__':
    try:
        load_resources()
    except Exception as e:
        logger.error(f"Failed to load resources: {e}", exc_info=True)
        
    port = int(os.environ.get('PORT', 5000))
    debug_mode = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug_mode)

