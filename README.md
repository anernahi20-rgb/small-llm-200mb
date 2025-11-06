# Small LLM 200MB 🤖

A compact **200MB** Language Model optimized for text generation with built-in error checking and quality validation.

## Features ✨

- **Compact Size**: ~200MB model that can run on limited hardware
- **Text Generation**: High-quality text generation with customizable parameters
- **Error Checking**: Comprehensive error handling and validation
- **Quality Analysis**: Built-in text quality scoring and metrics
- **Interactive Mode**: Command-line interface for easy interaction
- **Batch Processing**: Generate multiple texts programmatically
- **Easy Deployment**: Ready for GitHub hosting and cloud deployment

## Quick Start 🚀

### Installation

```bash
# Clone the repository
git clone https://github.com/anernahi20-rgb/small-llm-200mb.git
cd small-llm-200mb

# Install dependencies
pip install -r requirements.txt
```

### Usage

#### Interactive Mode
```bash
python interactive.py
```

#### Command Line
```bash
# Generate text with default settings
python generate.py --prompt "Once upon a time"

# Customize generation
python generate.py --prompt "The future of AI" --max-length 150 --temperature 0.9

# Save results
python generate.py --prompt "Hello world" --save-result output.json
```

#### Python API
```python
from model import TextGenerator

# Initialize generator
generator = TextGenerator()

# Generate text
result = generator.generate_text(
    prompt="Your prompt here",
    max_length=100,
    temperature=0.8
)

if result['success']:
    print(result['generated_text'])
    print(f"Quality score: {result['quality_score']['overall_score']}")
else:
    print(f"Error: {result['error']}")
```

## Model Architecture 🏗️

- **Size**: ~200MB (optimized for efficiency)
- **Vocabulary**: 8,000 tokens
- **Embedding Dimension**: 512
- **Transformer Layers**: 6
- **Attention Heads**: 8
- **Maximum Sequence Length**: 512 tokens

## Quality Features 🔍

### Error Checking
- Input validation
- Generation monitoring
- Exception handling
- Graceful error recovery

### Quality Metrics
- Word and character count
- Repetition analysis
- Punctuation checking
- Length appropriateness
- Overall quality scoring

### Generation Controls
- **Temperature**: Control randomness (0.1-2.0)
- **Top-k Sampling**: Limit token choices (1-100)
- **Max Length**: Control output length (1-512)

## Commands Reference 📖

### Interactive Mode Commands

| Command | Description |
|---------|-------------|
| `generate <prompt>` | Generate text from prompt |
| `settings` | Show current settings |
| `set temp <value>` | Set temperature (0.1-2.0) |
| `set length <value>` | Set max length (1-512) |
| `set topk <value>` | Set top-k (1-100) |
| `save <filename>` | Save last result to file |
| `info` | Show model information |
| `help` | Show commands help |
| `quit` | Exit program |

### Command Line Arguments

| Argument | Description | Default |
|----------|-------------|--------|
| `--prompt` | Input prompt (required) | - |
| `--max-length` | Maximum generation length | 100 |
| `--temperature` | Generation temperature | 0.8 |
| `--top-k` | Top-k sampling | 50 |
| `--model-path` | Path to saved model | None |
| `--save-result` | Save result to JSON | None |
| `--verbose` | Verbose logging | False |

## Output Format 📄

```json
{
  "success": true,
  "error": null,
  "generated_text": "Generated content here...",
  "prompt": "Original prompt",
  "quality_score": {
    "word_count": 25,
    "char_count": 145,
    "repetition_ratio": 0.85,
    "has_punctuation": true,
    "appropriate_length": true,
    "overall_score": 0.87
  },
  "token_count": 32,
  "model_size_mb": 198.5
}
```

## Error Handling 🛡️

The model includes comprehensive error handling for:
- Invalid prompts
- Out-of-range parameters
- Memory limitations
- Generation failures
- File I/O errors

## Performance 🚀

- **Model Size**: ~200MB
- **Memory Usage**: ~1GB RAM
- **Generation Speed**: ~10-50 tokens/second (CPU)
- **Startup Time**: <5 seconds

## Examples 💡

### Basic Generation
```bash
python generate.py --prompt "The weather today is"
# Output: "The weather today is sunny and warm with a gentle breeze..."
```

### Creative Writing
```bash
python generate.py --prompt "In a distant galaxy" --temperature 1.2 --max-length 200
```

### Formal Text
```bash
python generate.py --prompt "The report concludes that" --temperature 0.3
```

## Contributing 🤝

Contributions are welcome! Please feel free to:
- Report bugs
- Suggest features
- Submit pull requests
- Improve documentation

## License 📝

This project is open source and available under the MIT License.

## Support 💬

If you encounter any issues or have questions:
1. Check the error messages and quality scores
2. Try adjusting generation parameters
3. Use verbose mode for debugging
4. Open an issue on GitHub

---

**Made with ❤️ for efficient AI text generation**

*Model optimized for educational and research purposes*