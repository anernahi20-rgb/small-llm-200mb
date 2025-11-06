import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import re
from typing import List, Dict, Optional
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SmallLLM(nn.Module):
    """Compact LLM model (~200MB) optimized for text generation"""
    
    def __init__(self, vocab_size=8000, d_model=512, nhead=8, num_layers=6, 
                 max_seq_len=512, dropout=0.1):
        super(SmallLLM, self).__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        
        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Output layer
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        
        # Create position ids
        position_ids = torch.arange(seq_len, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        
        # Embeddings
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(position_ids)
        x = token_emb + pos_emb
        
        # Create causal mask
        causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        causal_mask = causal_mask.to(input_ids.device)
        
        # Transform
        x = self.transformer(x, mask=causal_mask)
        x = self.ln_f(x)
        
        # Output logits
        logits = self.head(x)
        
        return logits
    
    def get_model_size(self):
        """Calculate model size in MB"""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        size_mb = (param_size + buffer_size) / (1024 ** 2)
        return size_mb

class TextGenerator:
    """Text generation with quality checking and error handling"""
    
    def __init__(self, model_path: str = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        self.vocab = {}
        self.reverse_vocab = {}
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            self._create_model()
    
    def _create_model(self):
        """Create and initialize the model"""
        try:
            self.model = SmallLLM().to(self.device)
            self._create_vocab()
            logger.info(f"Model created with size: {self.model.get_model_size():.2f} MB")
        except Exception as e:
            logger.error(f"Error creating model: {e}")
            raise
    
    def _create_vocab(self):
        """Create a basic vocabulary"""
        # Basic vocabulary with common words and tokens
        common_words = [
            '<pad>', '<unk>', '<start>', '<end>', '\n', ' ',
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'must', 'this', 'that', 'these',
            'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him',
            'her', 'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their'
        ]
        
        # Add letters and digits
        for i in range(26):
            common_words.append(chr(ord('a') + i))
            common_words.append(chr(ord('A') + i))
        
        for i in range(10):
            common_words.append(str(i))
        
        # Add punctuation
        punctuation = '.,!?;:-()[]{}"\'\/'
        for p in punctuation:
            common_words.append(p)
        
        # Create vocab mapping
        self.vocab = {word: idx for idx, word in enumerate(common_words)}
        self.reverse_vocab = {idx: word for word, idx in self.vocab.items()}
        
        # Pad to vocab_size
        while len(self.vocab) < 8000:
            self.vocab[f'<token_{len(self.vocab)}>'] = len(self.vocab)
            self.reverse_vocab[len(self.reverse_vocab)] = f'<token_{len(self.reverse_vocab)}>'
    
    def tokenize(self, text: str) -> List[int]:
        """Simple tokenization"""
        tokens = []
        text = text.lower().strip()
        
        i = 0
        while i < len(text):
            found = False
            # Try to match longest token first
            for length in range(min(10, len(text) - i), 0, -1):
                token = text[i:i+length]
                if token in self.vocab:
                    tokens.append(self.vocab[token])
                    i += length
                    found = True
                    break
            
            if not found:
                # Use unknown token
                tokens.append(self.vocab.get('<unk>', 1))
                i += 1
        
        return tokens
    
    def detokenize(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text"""
        tokens = [self.reverse_vocab.get(tid, '<unk>') for tid in token_ids]
        return ''.join(tokens)
    
    def generate_text(self, prompt: str, max_length: int = 100, 
                     temperature: float = 0.8, top_k: int = 50) -> Dict:
        """Generate text with error checking and quality validation"""
        try:
            # Input validation
            if not prompt or not isinstance(prompt, str):
                return {
                    'success': False,
                    'error': 'Invalid prompt: must be non-empty string',
                    'generated_text': ''
                }
            
            if max_length <= 0 or max_length > 512:
                return {
                    'success': False,
                    'error': 'Invalid max_length: must be between 1 and 512',
                    'generated_text': ''
                }
            
            # Tokenize input
            input_ids = self.tokenize(prompt)
            if len(input_ids) == 0:
                return {
                    'success': False,
                    'error': 'Failed to tokenize input',
                    'generated_text': ''
                }
            
            # Generate
            self.model.eval()
            generated_ids = input_ids.copy()
            
            with torch.no_grad():
                for _ in range(max_length):
                    # Prepare input tensor
                    input_tensor = torch.tensor([generated_ids[-512:]], device=self.device)
                    
                    # Forward pass
                    logits = self.model(input_tensor)
                    next_token_logits = logits[0, -1, :] / temperature
                    
                    # Top-k filtering
                    if top_k > 0:
                        top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                        next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                        next_token_logits[top_k_indices] = top_k_logits
                    
                    # Sample next token
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, 1).item()
                    
                    generated_ids.append(next_token)
                    
                    # Check for end token
                    if next_token == self.vocab.get('<end>', 3):
                        break
            
            # Detokenize
            generated_text = self.detokenize(generated_ids)
            
            # Quality check
            quality_score = self._check_quality(generated_text)
            
            return {
                'success': True,
                'error': None,
                'generated_text': generated_text,
                'prompt': prompt,
                'quality_score': quality_score,
                'token_count': len(generated_ids),
                'model_size_mb': self.model.get_model_size()
            }
            
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return {
                'success': False,
                'error': f'Generation failed: {str(e)}',
                'generated_text': ''
            }
    
    def _check_quality(self, text: str) -> Dict:
        """Check the quality of generated text"""
        try:
            # Basic quality metrics
            word_count = len(text.split())
            char_count = len(text)
            
            # Check for repetition
            words = text.lower().split()
            unique_words = len(set(words))
            repetition_ratio = unique_words / max(word_count, 1)
            
            # Check for coherence (basic)
            has_punctuation = any(p in text for p in '.,!?;:')
            
            # Length check
            appropriate_length = 10 <= char_count <= 1000
            
            score = {
                'word_count': word_count,
                'char_count': char_count,
                'repetition_ratio': repetition_ratio,
                'has_punctuation': has_punctuation,
                'appropriate_length': appropriate_length,
                'overall_score': (repetition_ratio + (1 if has_punctuation else 0) + 
                                (1 if appropriate_length else 0)) / 3
            }
            
            return score
            
        except Exception as e:
            logger.error(f"Quality check error: {e}")
            return {'error': str(e), 'overall_score': 0.0}
    
    def save_model(self, path: str):
        """Save model and tokenizer"""
        try:
            save_dict = {
                'model_state_dict': self.model.state_dict(),
                'vocab': self.vocab,
                'reverse_vocab': self.reverse_vocab,
                'model_config': {
                    'vocab_size': self.model.vocab_size,
                    'd_model': self.model.d_model,
                    'max_seq_len': self.model.max_seq_len
                }
            }
            torch.save(save_dict, path)
            logger.info(f"Model saved to {path}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise
    
    def load_model(self, path: str):
        """Load model and tokenizer"""
        try:
            checkpoint = torch.load(path, map_location=self.device)
            
            # Recreate model
            config = checkpoint['model_config']
            self.model = SmallLLM(
                vocab_size=config['vocab_size'],
                d_model=config['d_model'],
                max_seq_len=config['max_seq_len']
            ).to(self.device)
            
            # Load state
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.vocab = checkpoint['vocab']
            self.reverse_vocab = checkpoint['reverse_vocab']
            
            logger.info(f"Model loaded from {path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise