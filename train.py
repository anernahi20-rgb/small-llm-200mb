#!/usr/bin/env python3
"""
Training script for Small LLM
Basic training loop with sample data
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from model import SmallLLM, TextGenerator
import logging
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleTextDataset(Dataset):
    """Simple dataset for training"""
    
    def __init__(self, texts, tokenizer, max_length=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        tokens = self.tokenizer.tokenize(text)
        
        # Pad or truncate
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        else:
            tokens = tokens + [0] * (self.max_length - len(tokens))
        
        input_ids = tokens[:-1]
        target_ids = tokens[1:]
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'target_ids': torch.tensor(target_ids, dtype=torch.long)
        }

def get_sample_data():
    """Generate sample training data"""
    sample_texts = [
        "Hello, how are you today?",
        "The weather is beautiful and sunny.",
        "I love learning about artificial intelligence.",
        "Python is a great programming language.",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning models can generate text.",
        "Natural language processing is fascinating.",
        "Deep learning requires lots of data.",
        "Transformers revolutionized AI research.",
        "Text generation is an exciting field.",
        "The sun rises in the east every morning.",
        "Books are a great source of knowledge.",
        "Technology continues to advance rapidly.",
        "Education is the key to success.",
        "Creativity and innovation drive progress."
    ]
    
    # Expand with variations
    expanded_texts = []
    for text in sample_texts:
        expanded_texts.append(text)
        expanded_texts.append(text.lower())
        expanded_texts.append(text.upper())
        # Add some variations
        words = text.split()
        if len(words) > 3:
            expanded_texts.append(' '.join(words[:-1]) + '.')
    
    return expanded_texts

def train_model(num_epochs=10, batch_size=4, learning_rate=1e-4, save_path='model.pth'):
    """Train the model"""
    
    # Initialize
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create generator and get sample data
    generator = TextGenerator()
    model = generator.model
    
    # Get training data
    texts = get_sample_data()
    logger.info(f"Training on {len(texts)} samples")
    
    # Create dataset and dataloader
    dataset = SimpleTextDataset(texts, generator, max_length=64)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Setup training
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    model.train()
    total_loss = 0
    
    logger.info("Starting training...")
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        num_batches = 0
        
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            target_ids = batch['target_ids'].to(device)
            
            # Forward pass
            optimizer.zero_grad()
            logits = model(input_ids)
            
            # Calculate loss
            loss = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            total_loss += loss.item()
            num_batches += 1
        
        avg_epoch_loss = epoch_loss / num_batches
        logger.info(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_epoch_loss:.4f}")
    
    avg_total_loss = total_loss / (num_epochs * len(dataloader))
    logger.info(f"Training completed! Average loss: {avg_total_loss:.4f}")
    
    # Save model
    generator.save_model(save_path)
    logger.info(f"Model saved to {save_path}")
    
    # Test generation
    logger.info("Testing generation...")
    model.eval()
    
    test_prompts = ["Hello", "The weather", "I think"]
    
    for prompt in test_prompts:
        result = generator.generate_text(prompt, max_length=20, temperature=0.8)
        if result['success']:
            logger.info(f"Prompt: '{prompt}' -> '{result['generated_text']}'")
        else:
            logger.error(f"Failed to generate for '{prompt}': {result['error']}")
    
    return generator

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Train Small LLM')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--save-path', type=str, default='model.pth', help='Save path')
    
    args = parser.parse_args()
    
    try:
        train_model(
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            save_path=args.save_path
        )
        print("✅ Training completed successfully!")
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())