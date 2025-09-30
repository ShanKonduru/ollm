"""
Simple example showing how to use the ModelTester class
"""
from model_tester import ModelTester

def test_single_model():
    """Test a single model with custom questions."""
    print("🧪 Single Model Test")
    print("=" * 30)
    
    # Initialize with your chosen model
    model_name = "llama3-1B-chat"  # Change this to test different models
    tester = ModelTester(model_name, device="cpu")
    
    # Load the model
    if tester.load_model():
        # Ask different questions
        questions = [
            "List 3 planets starting from Mercury",
            "What is the largest planet?",
            "How many planets are in our solar system?"
        ]
        
        for question in questions:
            print(f"\n❓ Question: {question}")
            response = tester.generate_response(
                system_message="You are a helpful astronomy assistant",
                user_message=question,
                max_tokens=50  # Override default if needed
            )
            print(f"✅ Answer: {response}")

def test_multiple_models():
    """Test multiple models with the same question."""
    print("\n🔄 Multiple Model Comparison")
    print("=" * 35)
    
    # Models to test (start with smaller ones)
    models_to_test = [
        "llama3-1B-chat",
        "llama3-3B-chat"  # Add more as needed
    ]
    
    question = "Name one planet"
    
    for model_name in models_to_test:
        print(f"\n🧪 Testing {model_name}...")
        try:
            tester = ModelTester(model_name, device="cpu")
            if tester.load_model():
                response = tester.quick_test(question)
                print(f"✅ {model_name} response: {response}")
            else:
                print(f"❌ Failed to load {model_name}")
        except Exception as e:
            print(f"❌ Error with {model_name}: {str(e)}")

def interactive_model_tester():
    """Interactive mode - ask questions to any model."""
    print("\n💬 Interactive Model Tester")
    print("=" * 30)
    
    # Show available models
    ModelTester.list_available_models()
    
    # Get user's model choice
    model_name = input("\n📝 Enter model name (or press Enter for llama3-1B-chat): ").strip()
    if not model_name:
        model_name = "llama3-1B-chat"
    
    try:
        tester = ModelTester(model_name, device="cpu")
        
        if tester.load_model():
            print(f"\n✅ {model_name} loaded successfully!")
            print("💡 Type 'quit' to exit")
            
            while True:
                question = input("\n❓ Your question: ").strip()
                if question.lower() in ['quit', 'exit', 'q']:
                    break
                
                if question:
                    response = tester.generate_response(
                        system_message="You are a helpful AI assistant",
                        user_message=question
                    )
        else:
            print(f"❌ Failed to load {model_name}")
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    print("🚀 OLLM Model Tester Examples")
    print("=" * 40)
    
    # Uncomment the test you want to run:
    
    # 1. Test single model with predefined questions
    test_single_model()
    
    # 2. Test multiple models with same question
    # test_multiple_models()
    
    # 3. Interactive mode - ask your own questions
    # interactive_model_tester()