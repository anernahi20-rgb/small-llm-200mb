#!/usr/bin/env python3
"""
Small LLM Text Generator
A compact 200MB model for text generation with error checking
"""

import argparse
import json
from model import TextGenerator
import logging

def main():
    parser = argparse.ArgumentParser(description='Generate text using Small LLM')
    parser.add_argument('--prompt', type=str, required=True, help='Input prompt for generation')
    parser.add_argument('--max-length', type=int, default=100, help='Maximum generation length')
    parser.add_argument('--temperature', type=float, default=0.8, help='Generation temperature')
    parser.add_argument('--top-k', type=int, default=50, help='Top-k sampling')
    parser.add_argument('--model-path', type=str, default=None, help='Path to saved model')
    parser.add_argument('--save-result', type=str, default=None, help='Save result to JSON file')
    parser.add_argument('--verbose', action='store_true', help='Verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    
    print("🤖 Small LLM Text Generator")
    print("=" * 40)
    
    try:
        # Initialize generator
        print("Loading model...")
        generator = TextGenerator(args.model_path)
        
        print(f"Model size: {generator.model.get_model_size():.2f} MB")
        print(f"Prompt: {args.prompt}")
        print("-" * 40)
        
        # Generate text
        result = generator.generate_text(
            prompt=args.prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k
        )
        
        # Display results
        if result['success']:
            print("✅ Generation successful!")
            print(f"Generated text: {result['generated_text']}")
            print(f"Token count: {result['token_count']}")
            print(f"Quality score: {result['quality_score']['overall_score']:.2f}")
            
            # Quality details
            quality = result['quality_score']
            print("\n📊 Quality Analysis:")
            print(f"  Words: {quality['word_count']}")
            print(f"  Characters: {quality['char_count']}")
            print(f"  Repetition ratio: {quality['repetition_ratio']:.2f}")
            print(f"  Has punctuation: {quality['has_punctuation']}")
            print(f"  Appropriate length: {quality['appropriate_length']}")
            
        else:
            print(f"❌ Generation failed: {result['error']}")
        
        # Save result if requested
        if args.save_result:
            with open(args.save_result, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"\n💾 Result saved to {args.save_result}")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())