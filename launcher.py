"""
Quick Model Launcher - Easy way to test any OLLM model
"""
from model_tester import ModelTester
from config import DEFAULT_MODEL, DEVICE, TEST_QUESTIONS, SYSTEM_MESSAGES

def quick_launch(model_name=None):
    """Quick launch with minimal setup."""
    if model_name is None:
        model_name = DEFAULT_MODEL
    
    print(f"🚀 Quick launching {model_name}...")
    
    tester = ModelTester(model_name, device=DEVICE)
    
    if tester.load_model():
        # Quick test
        response = tester.quick_test()
        print(f"\n🎯 Quick test completed!")
        return tester
    else:
        print(f"❌ Failed to load {model_name}")
        return None

def main():
    """Main launcher with menu options."""
    print("🎮 OLLM Model Launcher")
    print("=" * 25)
    
    # Show available models
    ModelTester.list_available_models()
    
    print("\n📋 Options:")
    print("1. Quick test with default model")
    print("2. Choose a specific model")
    print("3. Compare multiple models")
    print("4. Interactive mode")
    
    choice = input("\n🎯 Enter your choice (1-4): ").strip()
    
    if choice == "1":
        # Quick test with default model
        tester = quick_launch()
        if tester:
            print("✅ Ready for more testing!")
    
    elif choice == "2":
        # Choose specific model
        model_name = input("📝 Enter model name: ").strip()
        tester = quick_launch(model_name)
        
        if tester:
            question = input("❓ Ask a question (or press Enter for default): ").strip()
            if question:
                response = tester.generate_response(
                    SYSTEM_MESSAGES["default"],
                    question
                )
    
    elif choice == "3":
        # Compare models
        models = ["llama3-1B-chat", "llama3-3B-chat"]  # Add more as needed
        ModelTester.compare_models(models)
    
    elif choice == "4":
        # Interactive mode
        model_name = input("📝 Enter model name (or press Enter for default): ").strip()
        if not model_name:
            model_name = DEFAULT_MODEL
        
        tester = ModelTester(model_name, device=DEVICE)
        if tester.load_model():
            print(f"\n💬 Interactive mode with {model_name}")
            print("💡 Type 'quit' to exit")
            
            while True:
                question = input("\n❓ Your question: ").strip()
                if question.lower() in ['quit', 'exit', 'q']:
                    break
                
                if question:
                    response = tester.generate_response(
                        SYSTEM_MESSAGES["default"],
                        question
                    )
    
    else:
        print("❌ Invalid choice")

if __name__ == "__main__":
    main()