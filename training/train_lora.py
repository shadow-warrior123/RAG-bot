"""
LoRA Fine-tuning Training Script
Train domain-specific adapters using parameter-efficient fine-tuning
"""

import os
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List
import json

import torch
from datasets import load_dataset, Dataset
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback
)

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from config import settings
from src.models.lora_config import (
    LoRAConfig, 
    create_lora_model, 
    save_lora_adapter,
    get_lora_preset
)


@dataclass
class TrainingConfig:
    """Configuration for LoRA training"""
    # Model settings
    model_name: str = field(default_factory=lambda: settings.model_name)
    lora_preset: str = "medium"  # minimal, small, medium, large, full
    
    # Data settings
    train_file: Optional[str] = None
    eval_file: Optional[str] = None
    dataset_name: Optional[str] = None  # HuggingFace dataset
    dataset_config: Optional[str] = None
    text_column: str = "text"
    max_length: int = 512
    
    # Training settings
    output_dir: str = "./models/lora_adapter"
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 0.3
    
    # Optimization
    use_fp16: bool = True
    use_bf16: bool = False
    gradient_checkpointing: bool = True
    
    # Evaluation
    eval_steps: int = 100
    save_steps: int = 100
    logging_steps: int = 10
    eval_strategy: str = "steps"
    
    # Early stopping
    early_stopping_patience: int = 3
    
    # Other
    seed: int = 42
    load_in_4bit: bool = True


def load_training_data(
    config: TrainingConfig,
    tokenizer
) -> tuple:
    """
    Load and preprocess training data.
    
    Args:
        config: Training configuration
        tokenizer: Model tokenizer
        
    Returns:
        Tuple of (train_dataset, eval_dataset)
    """
    # Load from HuggingFace Hub or local files
    if config.dataset_name:
        dataset = load_dataset(
            config.dataset_name,
            config.dataset_config
        )
        train_data = dataset["train"]
        eval_data = dataset.get("validation") or dataset.get("test")
    elif config.train_file:
        train_data = load_dataset(
            "json" if config.train_file.endswith(".json") else "text",
            data_files=config.train_file
        )["train"]
        
        if config.eval_file:
            eval_data = load_dataset(
                "json" if config.eval_file.endswith(".json") else "text",
                data_files=config.eval_file
            )["train"]
        else:
            # Split train data
            split = train_data.train_test_split(test_size=0.1, seed=config.seed)
            train_data = split["train"]
            eval_data = split["test"]
    else:
        raise ValueError("Must provide either dataset_name or train_file")
    
    # Tokenize function
    def tokenize_function(examples):
        texts = examples[config.text_column]
        
        # Handle both string and list inputs
        if isinstance(texts, str):
            texts = [texts]
        
        return tokenizer(
            texts,
            truncation=True,
            max_length=config.max_length,
            padding="max_length",
            return_tensors="pt"
        )
    
    # Tokenize datasets
    train_tokenized = train_data.map(
        tokenize_function,
        batched=True,
        remove_columns=train_data.column_names
    )
    
    eval_tokenized = eval_data.map(
        tokenize_function,
        batched=True,
        remove_columns=eval_data.column_names
    ) if eval_data else None
    
    return train_tokenized, eval_tokenized


def create_qa_dataset(
    qa_pairs: List[dict],
    tokenizer,
    max_length: int = 512
) -> Dataset:
    """
    Create a dataset from question-answer pairs.
    
    Args:
        qa_pairs: List of {"question": ..., "answer": ...} dicts
        tokenizer: Model tokenizer
        max_length: Maximum sequence length
        
    Returns:
        HuggingFace Dataset
    """
    texts = []
    for pair in qa_pairs:
        prompt = f"Question: {pair['question']}\nAnswer: {pair['answer']}"
        texts.append(prompt)
    
    dataset = Dataset.from_dict({"text": texts})
    
    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length"
        )
    
    return dataset.map(tokenize, batched=True, remove_columns=["text"])


def train(config: TrainingConfig):
    """
    Run LoRA fine-tuning.
    
    Args:
        config: Training configuration
    """
    print("=" * 60)
    print("LoRA Fine-tuning")
    print("=" * 60)
    
    # Set seed
    torch.manual_seed(config.seed)
    
    # Get LoRA config
    lora_config = get_lora_preset(config.lora_preset)
    
    # Create model with LoRA
    print("\nLoading model with LoRA adapters...")
    model, tokenizer = create_lora_model(
        model_name=config.model_name,
        lora_config=lora_config,
        load_in_4bit=config.load_in_4bit
    )
    
    # Enable gradient checkpointing
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    # Load data
    print("\nLoading training data...")
    train_dataset, eval_dataset = load_training_data(config, tokenizer)
    print(f"Train samples: {len(train_dataset)}")
    if eval_dataset:
        print(f"Eval samples: {len(eval_dataset)}")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal LM, not masked LM
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        max_grad_norm=config.max_grad_norm,
        fp16=config.use_fp16 and torch.cuda.is_available(),
        bf16=config.use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        logging_steps=config.logging_steps,
        eval_strategy=config.eval_strategy if eval_dataset else "no",
        eval_steps=config.eval_steps if eval_dataset else None,
        save_strategy=config.eval_strategy,
        save_steps=config.save_steps,
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="eval_loss" if eval_dataset else None,
        greater_is_better=False,
        report_to="none",  # Disable wandb/tensorboard
        seed=config.seed,
        optim="adamw_torch"
    )
    
    # Callbacks
    callbacks = []
    if eval_dataset and config.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience)
        )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=callbacks
    )
    
    # Train
    print("\nStarting training...")
    print("-" * 60)
    trainer.train()
    
    # Save final adapter
    print("\nSaving LoRA adapter...")
    save_lora_adapter(model, Path(config.output_dir) / "final_adapter")
    
    # Save training config
    config_path = Path(config.output_dir) / "training_config.json"
    with open(config_path, "w") as f:
        json.dump({
            "model_name": config.model_name,
            "lora_preset": config.lora_preset,
            "num_epochs": config.num_epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "lora_r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
        }, f, indent=2)
    
    print(f"\nTraining complete! Adapter saved to: {config.output_dir}")


def main():
    """Main entry point with CLI arguments"""
    import argparse
    
    parser = argparse.ArgumentParser(description="LoRA Fine-tuning")
    parser.add_argument("--model", type=str, help="Model name")
    parser.add_argument("--train-file", type=str, help="Training data file")
    parser.add_argument("--eval-file", type=str, help="Evaluation data file")
    parser.add_argument("--dataset", type=str, help="HuggingFace dataset name")
    parser.add_argument("--output", type=str, default="./models/lora_adapter")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-preset", type=str, default="medium",
                       choices=["minimal", "small", "medium", "large", "full"])
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization")
    
    args = parser.parse_args()
    
    config = TrainingConfig(
        model_name=args.model or settings.model_name,
        train_file=args.train_file,
        eval_file=args.eval_file,
        dataset_name=args.dataset,
        output_dir=args.output,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lora_preset=args.lora_preset,
        load_in_4bit=not args.no_4bit
    )
    
    train(config)


if __name__ == "__main__":
    main()
