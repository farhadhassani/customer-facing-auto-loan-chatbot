"""
Fine-tune an open-source LLM for auto loan chatbot
Uses HuggingFace transformers library with optional PEFT (LoRA) support
"""

import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from pathlib import Path
import argparse
import os
from typing import Optional, List

# Try to import PEFT for LoRA support
try:
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel, prepare_model_for_kbit_training
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("⚠️ PEFT not available. Install with: pip install peft")
    print("   Full fine-tuning will be used instead of LoRA.")

# System message to enforce role and prevent off-topic responses
SYSTEM_MESSAGE = (
    "You are an auto loan specialist. "
    "First, provide a direct, concrete answer to the question. "
    "Then, if helpful, add empathy and extra explanation. "
    "You ONLY answer questions related to auto loans, vehicle financing, monthly payments, APR, and related topics. "
    "You never talk about your own car or personal life."
)

class AutoLoanChatbotTrainer:
    """Fine-tune LLM for auto loan customer service"""
    
    def __init__(self, model_name="microsoft/DialoGPT-medium", base_model_path=None, use_lora=True):
        """
        Initialize trainer
        
        Args:
            model_name: HuggingFace model name
            base_model_path: Path to local model (optional)
            use_lora: Whether to use LoRA for parameter-efficient fine-tuning
        """
        self.model_name = model_name
        self.base_model_path = base_model_path or model_name
        self.use_lora = use_lora and PEFT_AVAILABLE
        self.is_lora_model = False
        self.is_mistral = "mistral" in model_name.lower() or "llama" in model_name.lower()
        
        print(f"📥 Loading model: {self.base_model_path}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_path, trust_remote_code=True)
        
        # Set padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Load model with bfloat16 for A100 if available
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            torch_dtype=torch_dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
        
        # Resize model embeddings if needed
        self.model.resize_token_embeddings(len(self.tokenizer))
        
        # Enable gradient checkpointing to reduce memory usage
        # This trades compute for memory by recomputing activations during backward pass
        if hasattr(self.model, 'enable_input_require_grads'):
            self.model.enable_input_require_grads()
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable()
            print("✅ Gradient checkpointing enabled (reduces memory by ~40-50%)")
        
        # Setup LoRA
        if self.use_lora:
            print("🔧 Setting up LoRA for parameter-efficient fine-tuning...")
            self._setup_lora()
        else:
            print("ℹ️  Using full fine-tuning.")
    
    def _setup_lora(self):
        """Setup LoRA adapters for parameter-efficient fine-tuning"""
        if not PEFT_AVAILABLE:
            return
        
        # Target modules depend on architecture
        if self.is_mistral:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        else:
            target_modules = ["c_attn", "c_proj", "c_fc"]
            
        # LoRA configuration
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=16,  # Increased rank for better capacity
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=target_modules,
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.is_lora_model = True
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"✅ LoRA configured:")
        print(f"   Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.4f}%)")
        print(f"   Total parameters: {total_params:,}")
    
    def format_prompt(self, question: str, answer: str = None) -> str:
        """Format prompt based on model type"""
        if self.is_mistral:
            # Mistral / Llama format
            # <s>[INST] System: ... \n\n Question: ... [/INST] Answer: ... </s>
            prompt = f"<s>[INST] System: {SYSTEM_MESSAGE}\n\nQuestion: {question} [/INST]"
            if answer:
                prompt += f" {answer}</s>"
        else:
            # DialoGPT / GPT-2 format
            prompt = f"System: {SYSTEM_MESSAGE}\n\nQuestion: {question}\nAnswer:"
            if answer:
                prompt += f" {answer}<|endoftext|>"
        return prompt
    
    def load_training_data(self, data_file: str):
        """Load and format training data"""
        print(f"Loading training data from {data_file}...")
        with open(data_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        formatted_texts = []
        for item in data:
            text = self.format_prompt(item['question'], item['answer'])
            formatted_texts.append(text)
        
        print(f"✅ Formatted {len(formatted_texts)} training examples")
        return formatted_texts
    
    def tokenize_function(self, examples):
        """Tokenize text for training"""
        # Tokenize with truncation and padding
        tokenized = self.tokenizer(
            examples['text'],
            truncation=True,
            padding='max_length',
            max_length=1024,  # Increased context length
        )
        # Labels are same as input_ids for causal LM
        tokenized['labels'] = tokenized['input_ids'].copy()
        return tokenized
    
    def prepare_dataset(self, texts: list):
        """Prepare dataset for training"""
        dataset = Dataset.from_dict({'text': texts})
        tokenized_dataset = dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=['text']
        )
        return tokenized_dataset
    
    def train(self, training_data_file: str, output_dir: str = "models/auto_loan_chatbot", batch_size: int = 4):
        """
        Fine-tune the model
        """
        # Load and prepare data
        texts = self.load_training_data(training_data_file)
        dataset = self.prepare_dataset(texts)
        
        # Split into train/validation
        dataset = dataset.shuffle(seed=42)
        train_size = int(0.9 * len(dataset))
        train_dataset = dataset.select(range(train_size))
        val_dataset = dataset.select(range(train_size, len(dataset)))
        
        print(f"📈 Train set: {len(train_dataset)} samples")
        print(f"📈 Validation set: {len(val_dataset)} samples")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            overwrite_output_dir=True,
            num_train_epochs=3,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=2 if batch_size < 8 else 1,
            learning_rate=2e-4 if self.use_lora else 5e-5,
            warmup_steps=100,
            logging_steps=10,
            save_steps=500,
            eval_strategy="steps",
            eval_steps=250,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="loss",
            fp16=not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            report_to="none",
            dataloader_num_workers=4, # Speed up data loading
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
        )
        
        # Train
        print("🚀 Starting training...")
        trainer.train()
        
        # Save model
        print(f"💾 Saving model to {output_dir}...")
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        print("✅ Training complete!")
        return output_dir

def main():
    parser = argparse.ArgumentParser(description="Fine-tune LLM for auto loan chatbot")
    parser.add_argument("--model", type=str, default="microsoft/DialoGPT-medium", help="Model name")
    parser.add_argument("--data", type=str, default="data/training_data.json", help="Data file")
    parser.add_argument("--output", type=str, default="models/auto_loan_chatbot", help="Output dir")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per device")
    parser.add_argument("--use-lora", action="store_true", default=True, help="Use LoRA")
    
    args = parser.parse_args()
    
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    trainer = AutoLoanChatbotTrainer(model_name=args.model, use_lora=args.use_lora)
    trainer.train(args.data, args.output, args.batch_size)

if __name__ == "__main__":
    main()
