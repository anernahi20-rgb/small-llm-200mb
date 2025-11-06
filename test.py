#!/usr/bin/env python3
"""
Test script for Small LLM
Comprehensive testing of model functionality
"""

import unittest
import torch
import tempfile
import os
from model import SmallLLM, TextGenerator
import json

class TestSmallLLM(unittest.TestCase):
    """Test cases for Small LLM"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.generator = TextGenerator()
    
    def test_model_creation(self):
        """Test model initialization"""
        self.assertIsNotNone(self.generator.model)
        self.assertIsInstance(self.generator.model, SmallLLM)
        
        # Check model size
        size_mb = self.generator.model.get_model_size()
        self.assertLess(size_mb, 250)  # Should be under 250MB
        self.assertGreater(size_mb, 50)  # Should be over 50MB
    
    def test_tokenization(self):
        """Test tokenization and detokenization"""
        test_text = "hello world"
        tokens = self.generator.tokenize(test_text)
        
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)
        
        # Test detokenization
        reconstructed = self.generator.detokenize(tokens)
        self.assertIsInstance(reconstructed, str)
    
    def test_generation_success(self):
        """Test successful text generation"""
        result = self.generator.generate_text(
            prompt="hello",
            max_length=10,
            temperature=0.8
        )
        
        self.assertTrue(result['success'])
        self.assertIsNone(result['error'])
        self.assertIsInstance(result['generated_text'], str)
        self.assertGreater(len(result['generated_text']), 0)
        self.assertIn('quality_score', result)
    
    def test_generation_errors(self):
        """Test error handling in generation"""
        # Empty prompt
        result = self.generator.generate_text(prompt="")
        self.assertFalse(result['success'])
        self.assertIsNotNone(result['error'])
        
        # Invalid max_length
        result = self.generator.generate_text(prompt="test", max_length=0)
        self.assertFalse(result['success'])
        
        result = self.generator.generate_text(prompt="test", max_length=1000)
        self.assertFalse(result['success'])
        
        # Invalid prompt type
        result = self.generator.generate_text(prompt=None)
        self.assertFalse(result['success'])
    
    def test_quality_checking(self):
        """Test quality analysis"""
        result = self.generator.generate_text(
            prompt="the weather is",
            max_length=20
        )
        
        if result['success']:
            quality = result['quality_score']
            self.assertIn('word_count', quality)
            self.assertIn('char_count', quality)
            self.assertIn('repetition_ratio', quality)
            self.assertIn('overall_score', quality)
            
            # Check score ranges
            self.assertGreaterEqual(quality['overall_score'], 0.0)
            self.assertLessEqual(quality['overall_score'], 1.0)
    
    def test_model_save_load(self):
        """Test model saving and loading"""
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pth') as tmp:
            tmp_path = tmp.name
        
        try:
            # Save model
            self.generator.save_model(tmp_path)
            self.assertTrue(os.path.exists(tmp_path))
            
            # Create new generator and load
            new_generator = TextGenerator()
            new_generator.load_model(tmp_path)
            
            # Test that loaded model works
            result = new_generator.generate_text(
                prompt="test",
                max_length=5
            )
            
            # Should work (success or predictable failure)
            self.assertIsInstance(result, dict)
            self.assertIn('success', result)
            
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    def test_different_parameters(self):
        """Test generation with different parameters"""
        prompts = ["hello", "the cat", "once upon"]
        temperatures = [0.1, 0.8, 1.5]
        lengths = [5, 20, 50]
        
        for prompt in prompts:
            for temp in temperatures:
                for length in lengths:
                    result = self.generator.generate_text(
                        prompt=prompt,
                        max_length=length,
                        temperature=temp,
                        top_k=10
                    )
                    
                    # Should return a valid result structure
                    self.assertIsInstance(result, dict)
                    self.assertIn('success', result)
                    
                    if result['success']:
                        self.assertIsInstance(result['generated_text'], str)

class TestIntegration(unittest.TestCase):
    """Integration tests"""
    
    def test_full_pipeline(self):
        """Test complete generation pipeline"""
        generator = TextGenerator()
        
        # Test multiple generations
        prompts = [
            "The sun",
            "I think",
            "Technology",
            "In the future",
            "The book"
        ]
        
        results = []
        for prompt in prompts:
            result = generator.generate_text(
                prompt=prompt,
                max_length=15,
                temperature=0.7
            )
            results.append(result)
        
        # Check that we got some successful results
        successful = [r for r in results if r['success']]
        self.assertGreater(len(successful), 0)
        
        # Check result format
        for result in successful:
            self.assertIn('generated_text', result)
            self.assertIn('quality_score', result)
            self.assertIn('token_count', result)

def run_performance_test():
    """Run basic performance test"""
    print("🚀 Running performance test...")
    
    import time
    generator = TextGenerator()
    
    # Warm up
    generator.generate_text("warmup", max_length=5)
    
    # Time multiple generations
    start_time = time.time()
    num_tests = 10
    
    for i in range(num_tests):
        result = generator.generate_text(
            prompt=f"test {i}",
            max_length=20,
            temperature=0.8
        )
    
    end_time = time.time()
    avg_time = (end_time - start_time) / num_tests
    
    print(f"Average generation time: {avg_time:.3f} seconds")
    print(f"Model size: {generator.model.get_model_size():.2f} MB")
    
    return avg_time

def main():
    print("🧪 Running Small LLM Tests")
    print("=" * 40)
    
    # Run unit tests
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    # Run performance test
    run_performance_test()
    
    print("\n✅ All tests completed!")

if __name__ == '__main__':
    main()