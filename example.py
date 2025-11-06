#!/usr/bin/env python3
"""
Example usage of Small LLM
Demonstrates various features and use cases
"""

from model import TextGenerator
import json

def example_basic_generation():
    """Basic text generation example"""
    print("📝 Basic Generation Example")
    print("-" * 30)
    
    generator = TextGenerator()
    
    prompts = [
        "The weather today",
        "I love programming",
        "The future of AI",
        "Once upon a time"
    ]
    
    for prompt in prompts:
        result = generator.generate_text(
            prompt=prompt,
            max_length=30,
            temperature=0.8
        )
        
        if result['success']:
            print(f"Prompt: '{prompt}'")
            print(f"Generated: '{result['generated_text']}'")
            print(f"Quality: {result['quality_score']['overall_score']:.2f}")
            print()
        else:
            print(f"Failed for '{prompt}': {result['error']}")

def example_parameter_variation():
    """Demonstrate different parameter settings"""
    print("🎛️ Parameter Variation Example")
    print("-" * 35)
    
    generator = TextGenerator()
    prompt = "The cat sat on"
    
    # Different temperatures
    temperatures = [0.3, 0.8, 1.2]
    
    for temp in temperatures:
        result = generator.generate_text(
            prompt=prompt,
            max_length=25,
            temperature=temp,
            top_k=30
        )
        
        if result['success']:
            print(f"Temperature {temp}: '{result['generated_text']}'")
    
    print()

def example_quality_analysis():
    """Demonstrate quality analysis features"""
    print("📊 Quality Analysis Example")
    print("-" * 30)
    
    generator = TextGenerator()
    
    test_cases = [
        ("Short", 10),
        ("Medium length text", 50),
        ("Longer text generation with more details", 100)
    ]
    
    for prompt, length in test_cases:
        result = generator.generate_text(
            prompt=prompt,
            max_length=length,
            temperature=0.7
        )
        
        if result['success']:
            quality = result['quality_score']
            print(f"Prompt: '{prompt}'")
            print(f"Generated ({quality['word_count']} words): '{result['generated_text'][:50]}...'")
            print(f"Quality metrics:")
            print(f"  - Repetition ratio: {quality['repetition_ratio']:.2f}")
            print(f"  - Has punctuation: {quality['has_punctuation']}")
            print(f"  - Appropriate length: {quality['appropriate_length']}")
            print(f"  - Overall score: {quality['overall_score']:.2f}")
            print()

def example_error_handling():
    """Demonstrate error handling"""
    print("🛡️ Error Handling Example")
    print("-" * 28)
    
    generator = TextGenerator()
    
    error_cases = [
        ("", "Empty prompt"),
        (None, "None prompt"),
        ("test", "Invalid max_length", {'max_length': 0}),
        ("test", "Out of range temperature", {'temperature': 5.0})
    ]
    
    for case in error_cases:
        if len(case) == 2:
            prompt, description = case
            kwargs = {}
        else:
            prompt, description, kwargs = case
        
        result = generator.generate_text(prompt=prompt, **kwargs)
        
        print(f"{description}:")
        if result['success']:
            print(f"  ✅ Unexpected success: '{result['generated_text']}'")
        else:
            print(f"  ❌ Expected error: {result['error']}")
        print()

def example_batch_processing():
    """Demonstrate batch processing"""
    print("⚡ Batch Processing Example")
    print("-" * 30)
    
    generator = TextGenerator()
    
    # Multiple prompts for batch processing
    prompts = [
        "The morning sun",
        "In the garden",
        "Technology helps",
        "Learning is",
        "The ocean waves"
    ]
    
    results = []
    
    for i, prompt in enumerate(prompts):
        print(f"Processing {i+1}/{len(prompts)}: '{prompt}'")
        
        result = generator.generate_text(
            prompt=prompt,
            max_length=20,
            temperature=0.8
        )
        
        results.append({
            'prompt': prompt,
            'result': result
        })
    
    # Summary
    successful = [r for r in results if r['result']['success']]
    failed = [r for r in results if not r['result']['success']]
    
    print(f"\n📈 Batch Results:")
    print(f"  - Successful: {len(successful)}/{len(results)}")
    print(f"  - Failed: {len(failed)}/{len(results)}")
    
    if successful:
        avg_quality = sum(r['result']['quality_score']['overall_score'] 
                         for r in successful) / len(successful)
        print(f"  - Average quality: {avg_quality:.2f}")
    
    print()

def example_save_results():
    """Demonstrate saving results"""
    print("💾 Save Results Example")
    print("-" * 25)
    
    generator = TextGenerator()
    
    result = generator.generate_text(
        prompt="The best way to learn",
        max_length=50,
        temperature=0.7
    )
    
    if result['success']:
        # Save to file
        filename = "example_result.json"
        
        with open(filename, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"✅ Result saved to {filename}")
        print(f"Generated: '{result['generated_text']}'")
        print(f"Quality: {result['quality_score']['overall_score']:.2f}")
    else:
        print(f"❌ Generation failed: {result['error']}")
    
    print()

def main():
    print("🤖 Small LLM Examples")
    print("=" * 40)
    print()
    
    # Initialize and show model info
    generator = TextGenerator()
    print(f"Model loaded: {generator.model.get_model_size():.2f} MB")
    print(f"Vocabulary size: {len(generator.vocab)}")
    print()
    
    # Run examples
    try:
        example_basic_generation()
        example_parameter_variation()
        example_quality_analysis()
        example_error_handling()
        example_batch_processing()
        example_save_results()
        
        print("🎉 All examples completed successfully!")
        
    except Exception as e:
        print(f"❌ Example failed: {e}")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())