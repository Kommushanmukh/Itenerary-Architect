import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

print("🧠 Querying Llama 3.3 70B via LangChain...")

try:
    # Initialize the model wrapper
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2
    )
    
    # Send request
    response = llm.invoke("What are the two absolute closest historic spots to visit near Charminar?")
    
    print("\n✅ Success! LangChain integration works:")
    print(response.content)

except Exception as e:
    print(f"\n❌ LangChain Groq Call Failed: {e}")