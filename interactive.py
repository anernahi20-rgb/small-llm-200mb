#!/usr/bin/env python3
"""
Interactive Text Generation Interface
"""

import os
import json
from model import TextGenerator
from datetime import datetime

def print_banner():
    print("🤖 Small LLM Interactive Generator")
    print("===================================")
    print("A compact 200MB model for text generation")
    print("Type 'quit' to exit, 'help' for commands\n")

def print_help():
    print("Commands:")
    print("  generate <prompt>  - Generate text from prompt")
    print("  settings          - Show current settings")
    print("  set temp <value>  - Set temperature (0.1-2.0)")
    print("  set length <val>  - Set max length (1-512)")
    print("  set topk <value>  - Set top-k (1-100)")
    print("  save <filename>   - Save last result to file")
    print("  info             - Show model information")
    print("  help             - Show this help")
    print("  quit             - Exit the program\n")

def main():
    print_banner()
    
    # Initialize generator
    try:
        print("Loading model...")
        generator = TextGenerator()
        print(f"✅ Model loaded! Size: {generator.model.get_model_size():.2f} MB\n")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return 1
    
    # Settings
    settings = {
        'temperature': 0.8,
        'max_length': 100,
        'top_k': 50
    }
    
    last_result = None
    
    while True:
        try:
            user_input = input("💬 > ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == 'quit':
                print("Goodbye! 👋")
                break
            
            elif user_input.lower() == 'help':
                print_help()
            
            elif user_input.lower() == 'settings':
                print("Current Settings:")
                for key, value in settings.items():
                    print(f"  {key}: {value}")
                print()
            
            elif user_input.lower() == 'info':
                print(f"Model Information:")
                print(f"  Size: {generator.model.get_model_size():.2f} MB")
                print(f"  Vocabulary size: {generator.model.vocab_size}")
                print(f"  Model dimension: {generator.model.d_model}")
                print(f"  Max sequence length: {generator.model.max_seq_len}")
                print()
            
            elif user_input.startswith('set '):
                parts = user_input.split()
                if len(parts) >= 3:
                    param = parts[1].lower()
                    try:
                        value = float(parts[2])
                        if param == 'temp' or param == 'temperature':
                            if 0.1 <= value <= 2.0:
                                settings['temperature'] = value
                                print(f"✅ Temperature set to {value}")
                            else:
                                print("❌ Temperature must be between 0.1 and 2.0")
                        elif param == 'length':
                            if 1 <= value <= 512:
                                settings['max_length'] = int(value)
                                print(f"✅ Max length set to {int(value)}")
                            else:
                                print("❌ Max length must be between 1 and 512")
                        elif param == 'topk':
                            if 1 <= value <= 100:
                                settings['top_k'] = int(value)
                                print(f"✅ Top-k set to {int(value)}")
                            else:
                                print("❌ Top-k must be between 1 and 100")
                        else:
                            print(f"❌ Unknown parameter: {param}")
                    except ValueError:
                        print("❌ Invalid value. Please enter a number.")
                else:
                    print("❌ Usage: set <parameter> <value>")
                print()
            
            elif user_input.startswith('save '):
                if last_result:
                    filename = user_input[5:].strip()
                    if not filename:
                        filename = f"result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    try:
                        with open(filename, 'w') as f:
                            json.dump(last_result, f, indent=2)
                        print(f"✅ Result saved to {filename}")
                    except Exception as e:
                        print(f"❌ Failed to save: {e}")
                else:
                    print("❌ No result to save. Generate some text first.")
                print()
            
            elif user_input.startswith('generate '):
                prompt = user_input[9:].strip()
                if not prompt:
                    print("❌ Please provide a prompt")
                    continue
                
                print(f"Generating text for: '{prompt}'...")
                print("-" * 50)
                
                result = generator.generate_text(
                    prompt=prompt,
                    max_length=settings['max_length'],
                    temperature=settings['temperature'],
                    top_k=settings['top_k']
                )
                
                if result['success']:
                    print("✅ Generated Text:")
                    print(f"'{result['generated_text']}'")
                    print(f"\n📊 Stats: {result['token_count']} tokens, "
                          f"Quality: {result['quality_score']['overall_score']:.2f}")
                    last_result = result
                else:
                    print(f"❌ Generation failed: {result['error']}")
                print()
            
            else:
                # Treat as direct prompt
                print(f"Generating text for: '{user_input}'...")
                print("-" * 50)
                
                result = generator.generate_text(
                    prompt=user_input,
                    max_length=settings['max_length'],
                    temperature=settings['temperature'],
                    top_k=settings['top_k']
                )
                
                if result['success']:
                    print("✅ Generated Text:")
                    print(f"'{result['generated_text']}'")
                    print(f"\n📊 Stats: {result['token_count']} tokens, "
                          f"Quality: {result['quality_score']['overall_score']:.2f}")
                    last_result = result
                else:
                    print(f"❌ Generation failed: {result['error']}")
                print()
        
        except KeyboardInterrupt:
            print("\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    return 0

if __name__ == '__main__':
    exit(main())