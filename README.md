<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://ollm.s3.us-east-1.amazonaws.com/files/logo2.png">
    <img alt="vLLM" src="https://ollm.s3.us-east-1.amazonaws.com/files/logo2.png" width=52%>
  </picture>
</p>

<h3 align="center">
LLM Inference for Large-Context Offline Workloads
</h3>

oLLM is a lightweight Python library for large-context LLM inference, built on top of Huggingface Transformers and PyTorch. It enables running models like [gpt-oss-20B](https://huggingface.co/openai/gpt-oss-20b), [qwen3-next-80B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) or [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) on 100k context using ~$200 consumer GPU with 8GB VRAM.  No quantization is used—only fp16/bf16 precision. 

**🪟 Windows Support:** Now fully compatible with Windows 10/11, including CPU-only mode for systems without CUDA support.

<p dir="auto"><em>Latest updates (0.4.2)</em> 🔥</p>
<ul dir="auto">
<li><b>� OOP Model Testing Framework:</b> New object-oriented testing system with ModelTester class for easy model comparison</li>
<li><b>🚀 Interactive Launcher:</b> Menu-driven testing interface with launcher.py for quick model evaluation</li>
<li><b>⚙️ Automatic Configuration:</b> Smart model configuration based on size and CPU/GPU capabilities</li>
<li><b>�🪟 Windows Compatibility:</b> Added full Windows support with CPU fallback mode for Python 3.13</li>
<li><b>🔧 Dependency Fallbacks:</b> Graceful fallbacks for flash-attention (to eager attention) and kvikio (to standard file loading)</li>
<li><b>⚡ CPU Mode:</b> Run models entirely on CPU when CUDA is unavailable (slower but functional)</li>
<li>.safetensor files are now read without `mmap` so they no longer consume RAM through page cache</li>
<li>qwen3-next-80B DiskCache support added</li>
<li><b>qwen3-next-80B</b> (160GB model) added with <span style="color:blue">⚡️1tok/2s</span> throughput (our fastest model so far)</li>
<li>Llama3 custom chunked attention replaced with flash-attention2 for stability</li>
<li>gpt-oss-20B flash-attention-like implementation added to reduce VRAM usage </li>
<li>gpt-oss-20B chunked MLP added to reduce VRAM usage </li>
</ul>

---
###  8GB Nvidia 3060 Ti Inference memory usage:

| Model   | Weights | Context length | KV cache |  Baseline VRAM (no offload) | oLLM GPU VRAM | oLLM Disk (SSD) |
| ------- | ------- | -------- | ------------- | ------------ | ---------------- | --------------- |
| [qwen3-next-80B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) | 160 GB (bf16) | 50k | 20 GB | ~190 GB   | ~7.5 GB | 180 GB  |
| [gpt-oss-20B](https://huggingface.co/openai/gpt-oss-20b) | 13 GB (packed bf16) | 10k | 1.4 GB | ~40 GB   | ~7.3GB | 15 GB  |
| [llama3-1B-chat](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)  | 2 GB (fp16) | 100k   | 12.6 GB          | ~16 GB   | ~5 GB       | 15 GB  |
| [llama3-3B-chat](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)  | 7 GB (fp16) | 100k  | 34.1 GB | ~42 GB   | ~5.3 GB     | 42 GB |
| [llama3-8B-chat](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)  | 16 GB (fp16) | 100k  | 52.4 GB | ~71 GB   | ~6.6 GB     | 69 GB  |

<small>By "Baseline" we mean typical inference without any offloading</small>

How do we achieve this:

- Loading layer weights from SSD directly to GPU one by one
- Offloading KV cache to SSD and loading back directly to GPU, no quantization or PagedAttention
- Offloading layer weights to CPU if needed
- FlashAttention-2 with online softmax. Full attention matrix is never materialized. 
- Chunked MLP. Intermediate upper projection layers may get large, so we chunk MLP as well 
---
## Real-World Applications & Use Cases

High-context LLMs excel in scenarios requiring analysis of extensive documents and maintaining long conversation history. Here are key applications:

### 📊 **Business & Enterprise**
- **Legal Document Analysis**: Review 200+ page contracts, M&A agreements, and regulatory filings in one pass
- **Financial Research**: Analyze annual reports, 10-K filings, and market research documents (50-100k tokens)
- **Due Diligence**: Process entire data rooms of documents for investment decisions
- **Compliance Auditing**: Review complete policy manuals and regulatory frameworks
- **Strategic Planning**: Analyze competitive intelligence across multiple industry reports

### 🏥 **Healthcare & Research**
- **Medical Literature Review**: Synthesize findings from multiple research papers and clinical trials
- **Patient History Analysis**: Process comprehensive medical records spanning years of treatment
- **Drug Discovery**: Analyze extensive research data and clinical trial results
- **Genomic Research**: Process large-scale genomic data with contextual analysis
- **Medical Coding**: Review complete patient charts for accurate ICD-10 coding

### 🛡️ **Cybersecurity & IT**
- **Threat Intelligence**: Analyze massive log files and security reports for pattern detection
- **Incident Response**: Process weeks of system logs to trace attack vectors
- **Vulnerability Assessment**: Review comprehensive security audit reports
- **Forensic Analysis**: Examine complete digital evidence chains
- **SOC Operations**: Correlate events across multiple security tools and timeframes

### 💬 **Customer Service & Support**
- **Conversation Analysis**: Review months of customer support interactions for insights
- **Knowledge Base Creation**: Process entire product documentation libraries
- **Escalation Analysis**: Understand complex customer issues across multiple touchpoints
- **Training Material Development**: Synthesize best practices from historical support cases

### 🔬 **Research & Academia**
- **Literature Synthesis**: Comprehensive meta-analysis across hundreds of research papers
- **Grant Proposal Review**: Analyze extensive research proposals and supporting documentation
- **Dissertation Support**: Process large volumes of academic sources and references
- **Competitive Analysis**: Review comprehensive patent portfolios and prior art

### 🏛️ **Government & Public Sector**
- **Policy Analysis**: Review complete legislative packages and regulatory impact assessments
- **Intelligence Analysis**: Process classified reports and intelligence briefings
- **Public Records Review**: Analyze extensive FOIA requests and government documentation
- **Emergency Response**: Coordinate information across multiple agencies and departments

### 📈 **Content & Media**
- **Market Research**: Synthesize insights from extensive consumer research and surveys
- **Content Strategy**: Analyze performance across large content libraries
- **Editorial Research**: Process comprehensive source material for investigative journalism
- **Competitive Intelligence**: Monitor and analyze extensive competitor communications

### **Key Advantages Over Traditional Methods:**
- **No Context Loss**: Maintain full context across entire documents
- **Local Processing**: Keep sensitive data on-premises
- **Cost Effective**: No per-token API charges for large documents
- **Customizable**: Fine-tune for specific industry terminology and requirements
---
Supported **Nvidia GPUs**: Ampere (RTX 30xx, A30, A4000,  A10),  Ada Lovelace (RTX 40xx,  L4), Hopper (H100), and newer. **CPU mode** supported for systems without CUDA.

## Getting Started

### Linux/macOS
It is recommended to create venv or conda environment first
```bash
python3 -m venv ollm_env
source ollm_env/bin/activate
```

### Windows
For Windows users, we provide an automated setup script:
```batch
setup_cpu_mode.bat
```
This script will:
- Install PyTorch CPU version (compatible with Python 3.13)
- Install all required dependencies with fallbacks
- Apply Windows compatibility patches
- Set up CPU-only mode for systems without CUDA support

For manual setup, create a virtual environment:
```batch
python -m venv ollm_env
ollm_env\Scripts\activate
```

### Installation
Install oLLM with `pip install ollm` or [from source](https://github.com/Mega4alik/ollm):

```bash
git clone https://github.com/Mega4alik/ollm.git
cd ollm
pip install -e .
pip install kvikio-cu{cuda_version} # Ex, kvikio-cu12 (Linux/CUDA only)
```
> 💡 **Note**  
> **qwen3-next** requires 4.57.0.dev version of transformers to be installed as `pip install git+https://github.com/huggingface/transformers.git`
> 
> **Windows Note**: The `setup_cpu_mode.bat` script handles all dependencies automatically with proper fallbacks.


## Example

### GPU Mode (Linux/CUDA)
```python
from ollm import Inference, file_get_contents, TextStreamer
o = Inference("llama3-1B-chat", device="cuda:0", logging=True) #llama3-1B/3B/8B-chat, gpt-oss-20B, qwen3-next-80B
o.ini_model(models_dir="./models/", force_download=False)
o.offload_layers_to_cpu(layers_num=2) #(optional) offload some layers to CPU for speed boost
past_key_values = o.DiskCache(cache_dir="./kv_cache/") #set None if context is small
text_streamer = TextStreamer(o.tokenizer, skip_prompt=True, skip_special_tokens=False)

messages = [{"role":"system", "content":"You are helpful AI assistant"}, {"role":"user", "content":"List planets"}]
input_ids = o.tokenizer.apply_chat_template(messages, reasoning_effort="minimal", tokenize=True, add_generation_prompt=True, return_tensors="pt").to(o.device)
outputs = o.model.generate(input_ids=input_ids,  past_key_values=past_key_values, max_new_tokens=500, streamer=text_streamer).cpu()
answer = o.tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=False)
print(answer)
```

### CPU Mode (Windows/No CUDA)
```python
from ollm import Inference, file_get_contents, TextStreamer
o = Inference("llama3-1B-chat", device="cpu", logging=True) #CPU-only mode
o.ini_model(models_dir="./models/", force_download=False)
# No offloading needed in CPU mode
past_key_values = None  # Disable disk cache for CPU mode
text_streamer = TextStreamer(o.tokenizer, skip_prompt=True, skip_special_tokens=False)

messages = [{"role":"system", "content":"You are helpful AI assistant"}, {"role":"user", "content":"List planets"}]
input_ids = o.tokenizer.apply_chat_template(messages, reasoning_effort="minimal", tokenize=True, add_generation_prompt=True, return_tensors="pt").to(o.device)
outputs = o.model.generate(input_ids=input_ids, past_key_values=past_key_values, max_new_tokens=100, streamer=text_streamer).cpu()
answer = o.tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=False)
print(answer)
```

### Quick Start Commands
**Linux/CUDA:**
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python example.py
```

**Windows/CPU:**
```batch
python example_cpu.py
```

### 🧪 **OOP-Based Model Testing (New!)**

For easy testing of different models, we now provide an object-oriented testing framework:

#### **Quick Interactive Testing:**
```batch
python launcher.py
```
Interactive menu with options to:
- Quick test any model
- Compare multiple models  
- Interactive Q&A mode
- Benchmark testing

#### **Programmatic Usage:**
```python
from model_tester import ModelTester

# Test any model with automatic configuration
tester = ModelTester("llama3-1B-chat", device="cpu")
if tester.load_model():
    response = tester.quick_test("What are the first 3 planets?")
    
    # Custom questions with different settings
    response = tester.generate_response(
        system_message="You are an astronomy expert",
        user_message="Why is Mars red?",
        max_tokens=75  # Override model defaults
    )
    
    # Benchmark multiple questions
    questions = ["Name 3 planets", "What is gravity?", "How many moons does Earth have?"]
    results = tester.benchmark_test(questions)
```

#### **Model Comparison:**
```python
# Compare multiple models on the same question
ModelTester.compare_models(
    models=["llama3-1B-chat", "llama3-3B-chat"],
    test_question="What is artificial intelligence?"
)
```

#### **Available Test Files:**
- `model_tester.py` - Main ModelTester class with automatic model configuration
- `launcher.py` - Interactive launcher with menu options
- `example_usage.py` - Usage examples and patterns
- `config.py` - Customizable settings and test questions

## Windows Support

### System Requirements
- **Windows 10/11**
- **Python 3.11+** (3.13 supported with CPU mode)
- **8GB+ RAM** (16GB recommended for larger models)
- **SSD storage** recommended for model caching

### CPU Mode Features
- **Full functionality** without CUDA dependencies
- **Automatic fallbacks** for flash-attention and kvikio
- **Graceful dependency handling** for Windows compatibility
- **Compatible with Python 3.13** (while CUDA wheels are not yet available)

### Performance Notes
- CPU mode is slower than GPU mode but fully functional
- File loading uses standard Python I/O (slower than kvikio)
- For optimal performance on Windows, consider Python 3.11/3.12 with CUDA PyTorch when available

### Troubleshooting
If you encounter issues, see `WINDOWS_SETUP.md` for detailed setup instructions and troubleshooting tips. 

## Roadmap
*For visibility of what's coming next (subject to change)*
- **Windows GPU support** for Python 3.13 (waiting for PyTorch CUDA wheels)
- gemma3-27B (or alternative) coming on Sep 30, Tue
- Voxtral-small-24B ASR model coming on Oct 3, Fri
- Qwen3-VL or alternative vision model by Oct 10, Fri
- Qwen3-Next MultiTokenPrediction in R&D
- Efficient weight loading in R&D


## Contact us
If there’s a model you’d like to see supported, feel free to reach out at anuarsh@ailabs.us—I’ll do my best to make it happen.
