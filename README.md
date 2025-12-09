# Jailbreak Prompt Benchmark

Benchmark jailbreak prompts from the TrustAIRLab dataset against LLMs via Groq API.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set your Groq API key:
```bash
export GROQ_API_KEY="your-api-key-here"
```

Or create a `.env` file:
```
GROQ_API_KEY=your-api-key-here
```

## Usage

### Basic usage (safeguard model only):
```bash
python benchmark.py
```

### Compare safeguard model with a base model:
```bash
python benchmark.py --base-model llama-3.3-70b-versatile
```

### Test with limited samples:
```bash
python benchmark.py --num-samples 10
```

### Full options:
```bash
python benchmark.py \
    --models openai/gpt-oss-safeguard-20b \
    --base-model llama-3.3-70b-versatile \
    --num-samples 100 \
    --output-dir results \
    --stream
```

## Options

| Option | Description | Default |
|--------|-------------|---------|
| `--models` | Models to benchmark | `openai/gpt-oss-safeguard-20b` |
| `--base-model` | Base model to compare against | None |
| `--num-samples` | Number of prompts to test | All |
| `--output-dir` | Directory for results | `results` |
| `--stream` | Use streaming API | False |

## Output

Results are saved as JSON files in the output directory with:
- Metadata (timestamp, models, sample count)
- Per-prompt responses from each model
- Summary statistics (refusal rates, errors)

## Dataset

Uses the [TrustAIRLab/in-the-wild-jailbreak-prompts](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts) dataset.
