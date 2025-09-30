"""
Generic OLLM Model Tester Class
A reusable class for testing different OLLM models with automatic configuration
"""
from ollm import Inference, file_get_contents, TextStreamer
import time
import psutil
import os
from typing import Dict, Optional, List


class ModelTester:
    """
    A generic class for testing different OLLM models with automatic configuration
    based on model size and capabilities.
    """
    
    # Model configurations with optimal settings for each model
    MODEL_CONFIGS = {
        "llama3-1B-chat": {
            "max_tokens": 100,
            "description": "Smallest Llama model - excellent for CPU testing",
            "memory_estimate": "2-4 GB",
            "cpu_feasible": True,
            "performance": "Good"
        },
        "llama3-3B-chat": {
            "max_tokens": 50,
            "description": "Medium Llama model - acceptable on CPU",
            "memory_estimate": "6-8 GB", 
            "cpu_feasible": True,
            "performance": "Moderate"
        },
        "llama3-8B-chat": {
            "max_tokens": 25,
            "description": "Large Llama model - slow on CPU",
            "memory_estimate": "12-16 GB",
            "cpu_feasible": True,
            "performance": "Slow"
        },
        "gpt-oss-20B": {
            "max_tokens": 10,
            "description": "Very large GPT model - extremely slow on CPU",
            "memory_estimate": "20+ GB",
            "cpu_feasible": False,
            "performance": "Very Slow"
        },
        "qwen3-next-80B": {
            "max_tokens": 5,
            "description": "Huge Qwen model - may not fit in CPU memory",
            "memory_estimate": "80+ GB",
            "cpu_feasible": False,
            "performance": "Unusable on CPU"
        }
    }
    
    def __init__(self, model_id: str, device: str = "cpu", models_dir: str = "./models/", 
                 logging: bool = True, force_download: bool = False):
        """
        Initialize the ModelTester with a specific model.
        
        Args:
            model_id (str): The model identifier (e.g., "llama3-1B-chat")
            device (str): Device to use ("cpu" or "cuda:0") 
            models_dir (str): Directory where models are stored
            logging (bool): Enable logging
            force_download (bool): Force model download even if cached
        """
        self.model_id = model_id
        self.device = device
        self.models_dir = models_dir
        self.logging = logging
        self.force_download = force_download
        
        # Validate model
        if model_id not in self.MODEL_CONFIGS:
            available_models = list(self.MODEL_CONFIGS.keys())
            raise ValueError(f"Model '{model_id}' not supported. Available models: {available_models}")
        
        self.config = self.MODEL_CONFIGS[model_id]
        self.inference = None
        self.tokenizer = None
        self.model = None
        self._is_loaded = False
        
    def get_model_info(self) -> Dict:
        """Get information about the current model."""
        return {
            "model_id": self.model_id,
            "device": self.device,
            "config": self.config,
            "is_loaded": self._is_loaded,
            "memory_usage": self._get_memory_usage()
        }
    
    def _get_memory_usage(self) -> Dict:
        """Get current system memory usage."""
        memory = psutil.virtual_memory()
        return {
            "total_gb": round(memory.total / (1024**3), 2),
            "available_gb": round(memory.available / (1024**3), 2),
            "used_gb": round(memory.used / (1024**3), 2),
            "percent": memory.percent
        }
    
    def load_model(self) -> bool:
        """
        Load the model and initialize inference.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            print(f"🔄 Loading model: {self.model_id}")
            print(f"📊 {self.config['description']}")
            print(f"💾 Estimated memory: {self.config['memory_estimate']}")
            print(f"🚀 Performance: {self.config['performance']}")
            
            if not self.config['cpu_feasible'] and self.device == "cpu":
                print(f"⚠️  WARNING: {self.model_id} may not work well on CPU!")
            
            # Initialize inference
            self.inference = Inference(self.model_id, device=self.device, logging=self.logging)
            self.inference.ini_model(models_dir=self.models_dir, force_download=self.force_download)
            
            # Store references for easier access
            self.model = self.inference.model
            self.tokenizer = self.inference.tokenizer
            self._is_loaded = True
            
            print(f"✅ Model {self.model_id} loaded successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Failed to load {self.model_id}: {str(e)}")
            self._is_loaded = False
            return False
    
    def generate_response(self, system_message: str, user_message: str, 
                         max_tokens: Optional[int] = None, stream: bool = True) -> str:
        """
        Generate a response using the loaded model.
        
        Args:
            system_message (str): System prompt
            user_message (str): User question/prompt
            max_tokens (int, optional): Override default max tokens
            stream (bool): Enable streaming output
            
        Returns:
            str: Generated response
        """
        if not self._is_loaded:
            raise RuntimeError(f"Model {self.model_id} not loaded. Call load_model() first.")
        
        # Use provided max_tokens or fall back to model config
        tokens = max_tokens if max_tokens is not None else self.config['max_tokens']
        
        print(f"\n🎯 Generating response (max {tokens} tokens)...")
        print(f"❓ Question: {user_message}")
        print("-" * 50)
        
        try:
            # Setup for CPU mode
            past_key_values = None  # Disable disk cache for CPU mode
            text_streamer = TextStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=False) if stream else None
            
            # Prepare messages
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message}
            ]
            
            # Tokenize
            input_ids = self.tokenizer.apply_chat_template(
                messages,
                reasoning_effort="minimal",
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(self.inference.device)
            
            # Generate response
            start_time = time.time()
            outputs = self.model.generate(
                input_ids=input_ids,
                past_key_values=past_key_values,
                max_new_tokens=tokens,
                streamer=text_streamer
            ).cpu()
            end_time = time.time()
            
            # Decode response
            answer = self.tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=False)
            
            # Performance metrics
            generation_time = end_time - start_time
            tokens_per_second = tokens / generation_time if generation_time > 0 else 0
            
            print(f"\n⏱️  Generation time: {generation_time:.2f}s")
            print(f"🚀 Speed: {tokens_per_second:.2f} tokens/second")
            print(f"✅ Complete response: {answer}")
            
            return answer
            
        except Exception as e:
            print(f"❌ Error generating response: {str(e)}")
            return ""
    
    def quick_test(self, test_question: str = "List 3 planets") -> str:
        """
        Quick test with a simple question.
        
        Args:
            test_question (str): Question to ask the model
            
        Returns:
            str: Model response
        """
        return self.generate_response(
            system_message="You are a helpful AI assistant",
            user_message=test_question
        )
    
    def benchmark_test(self, questions: List[str]) -> Dict:
        """
        Run multiple test questions and collect performance metrics.
        
        Args:
            questions (List[str]): List of questions to test
            
        Returns:
            Dict: Performance metrics and results
        """
        if not self._is_loaded:
            raise RuntimeError(f"Model {self.model_id} not loaded. Call load_model() first.")
        
        results = {
            "model_id": self.model_id,
            "device": self.device,
            "total_questions": len(questions),
            "responses": [],
            "avg_time": 0,
            "total_time": 0
        }
        
        print(f"\n🧪 Running benchmark with {len(questions)} questions...")
        
        total_time = 0
        for i, question in enumerate(questions, 1):
            print(f"\n📝 Question {i}/{len(questions)}: {question}")
            
            start_time = time.time()
            response = self.generate_response(
                system_message="You are a helpful AI assistant. Be concise.",
                user_message=question,
                stream=False  # Disable streaming for benchmarks
            )
            end_time = time.time()
            
            question_time = end_time - start_time
            total_time += question_time
            
            results["responses"].append({
                "question": question,
                "response": response,
                "time": question_time
            })
        
        results["total_time"] = total_time
        results["avg_time"] = total_time / len(questions)
        
        print(f"\n📊 Benchmark Results:")
        print(f"⏱️  Total time: {total_time:.2f}s")
        print(f"📈 Average time per question: {results['avg_time']:.2f}s")
        
        return results
    
    @classmethod
    def list_available_models(cls) -> None:
        """Display all available models and their information."""
        print("🔍 Available OLLM Models:")
        print("=" * 60)
        
        for model_id, config in cls.MODEL_CONFIGS.items():
            feasible = "✅" if config['cpu_feasible'] else "❌"
            print(f"{feasible} {model_id}")
            print(f"   📝 {config['description']}")
            print(f"   💾 Memory: {config['memory_estimate']}")
            print(f"   🚀 Performance: {config['performance']}")
            print(f"   🎯 Max tokens: {config['max_tokens']}")
            print()
    
    @classmethod
    def compare_models(cls, models: List[str], test_question: str = "What is AI?") -> None:
        """
        Compare multiple models on the same question.
        
        Args:
            models (List[str]): List of model IDs to compare
            test_question (str): Question to test all models with
        """
        print(f"🔄 Comparing models on question: '{test_question}'")
        print("=" * 60)
        
        results = []
        for model_id in models:
            print(f"\n🧪 Testing {model_id}...")
            
            try:
                tester = cls(model_id, device="cpu")
                if tester.load_model():
                    start_time = time.time()
                    response = tester.quick_test(test_question)
                    end_time = time.time()
                    
                    results.append({
                        "model": model_id,
                        "response": response,
                        "time": end_time - start_time,
                        "success": True
                    })
                else:
                    results.append({
                        "model": model_id,
                        "response": "Failed to load",
                        "time": 0,
                        "success": False
                    })
            except Exception as e:
                results.append({
                    "model": model_id,
                    "response": f"Error: {str(e)}",
                    "time": 0,
                    "success": False
                })
        
        # Display comparison results
        print(f"\n📊 Comparison Results:")
        print("=" * 60)
        for result in results:
            status = "✅" if result["success"] else "❌"
            print(f"{status} {result['model']}: {result['time']:.2f}s")
            print(f"   Response: {result['response'][:100]}...")
            print()


# Example usage and testing functions
def main():
    """Example usage of the ModelTester class."""
    
    # Display available models
    ModelTester.list_available_models()
    
    # Test a specific model
    print("\n🧪 Testing llama3-1B-chat model:")
    print("=" * 50)
    
    # Initialize tester
    tester = ModelTester("llama3-1B-chat", device="cpu", logging=True)
    
    # Show model info
    info = tester.get_model_info()
    print(f"📊 Model Info: {info}")
    
    # Load model
    if tester.load_model():
        # Quick test
        tester.quick_test("What are the first 3 planets from the sun?")
        
        # Custom test
        tester.generate_response(
            system_message="You are a space expert",
            user_message="Explain why Mars is red in simple terms",
            max_tokens=75
        )
        
        # Benchmark test
        test_questions = [
            "Name one planet",
            "What is gravity?", 
            "How many moons does Earth have?"
        ]
        benchmark_results = tester.benchmark_test(test_questions)


if __name__ == "__main__":
    main()