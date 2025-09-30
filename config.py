"""
Configuration file for OLLM Model Tester
Edit these settings to customize model testing behavior
"""

# Default model to use
DEFAULT_MODEL = "llama3-1B-chat"

# Device configuration
DEVICE = "cpu"  # Change to "cuda:0" if you have GPU support

# Model directory
MODELS_DIR = "./models/"

# Enable logging
ENABLE_LOGGING = True

# Force download models (even if cached)
FORCE_DOWNLOAD = False

# Custom test questions for benchmarking
TEST_QUESTIONS = [
    "List 3 planets starting from Mercury",
    "What is the largest planet in our solar system?",
    "How many moons does Earth have?",
    "What is gravity?",
    "Name the hottest planet",
    "Which planet is closest to the sun?"
]

# System messages for different use cases
SYSTEM_MESSAGES = {
    "default": "You are a helpful AI assistant",
    "astronomy": "You are a knowledgeable astronomy expert",
    "simple": "You are a helpful assistant. Give short, simple answers",
    "detailed": "You are an expert assistant. Provide detailed explanations"
}

# Model testing preferences
QUICK_TEST_QUESTION = "Name one planet"
DEFAULT_MAX_TOKENS = None  # None = use model defaults

# Performance testing
BENCHMARK_ENABLED = True
STREAMING_ENABLED = True

# Memory monitoring
SHOW_MEMORY_USAGE = True