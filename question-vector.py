import faiss
import openai
import numpy as np
import pickle
import os
import textwrap
from sentence_transformers import SentenceTransformer

def format_answer(text, width=70, indent="   "):
    """
    Format answer text with proper indentation and line wrapping.
    
    Args:
        text (str): The answer text to format
        width (int): Maximum line width before wrapping
        indent (str): Indentation string for wrapped lines
    
    Returns:
        str: Formatted text with consistent indentation
    """
    # Split text into paragraphs
    paragraphs = text.split('\n\n')
    formatted_paragraphs = []
    
    for paragraph in paragraphs:
        if paragraph.strip():
            # Wrap each paragraph and add consistent indentation
            wrapped = textwrap.fill(
                paragraph.strip(), 
                width=width, 
                initial_indent=indent,
                subsequent_indent=indent
            )
            formatted_paragraphs.append(wrapped)
    
    return '\n\n'.join(formatted_paragraphs)

# Create a client object to pass the settings
client = openai.OpenAI(
    api_key="not-needed",  # Dummy key to bypass the client-side check
    base_url="http://localhost:11434/v1"  # Ollama's default port is 11434
)

# Load the Sentence Transformer model once
try:
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✅ Embedding model 'all-MiniLM-L6-v2' loaded successfully.")
except Exception as e:
    print(f"❌ Error loading embedding model: {e}")
    print("Please ensure 'sentence-transformers' is installed: pip install sentence-transformers")
    embedding_model = None

def ask_question(question):
    if not os.path.exists("vectors.index") or not os.path.exists("chunks.pkl"):
        print("❌ Error: Vector database not found!")
        return None
    if embedding_model is None:
        return None

    try:
        index = faiss.read_index("vectors.index")  # This line needs 8 spaces of indentation
        with open("chunks.pkl", "rb") as f:
            data = pickle.load(f)

      

        chunks = data['chunks']
        metadata = data['metadata']
        total_pages = data['total_pages']

        print("🔄 Generating question embedding...")
        query_vector = embedding_model.encode(question).reshape(1, -1)
                
        scores, indices = index.search(query_vector.astype('float32'), 3)

        print(f"🔍 Found {len(indices[0])} relevant chunks:")
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            page_num = metadata[idx]['estimated_page']
            print(f"   Chunk {i + 1}: Distance {score:.3f} (≈Page {page_num})")

        context_parts = []
        for idx in indices[0]:
            chunk_text = chunks[idx]
            page_num = metadata[idx]['estimated_page']
            context_parts.append(f"[Page {page_num}]: {chunk_text}")

        context = '\n\n'.join(context_parts)

        # Use the 'client' object to make the API call
        response = client.chat.completions.create(
            model="phi3",
            messages=[{
                "role": "system",
                "content": f"You are answering questions about a {total_pages}-page document. When providing answers, mention page numbers when relevant."
            }, {
                "role": "user",
                "content": f"Context: {context}\n\nQuestion: {question}\n\nAnswer based on the context:"
            }]
        )
        return response.choices[0].message.content

    except Exception as e:
        print(f"❌ Error processing question: {str(e)}")
        return None

def main():
    if not os.path.exists("vectors.index") or not os.path.exists("chunks.pkl"):
        print("❌ Please run the vectorization script first.")
        return

    print("\n" + "=" * 60)
    print("🤖 RAG System Ready! Ask me questions about your PDF")
    print("=" * 60)

    while True:
        question = input("\n❓ Your question: ").strip()
        if question.lower() in ['bye', 'quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        if not question:
            print("⚠️ Please enter a question!")
            continue

        print("🔍 Searching and generating answer...")
        answer = ask_question(question)
        if answer:
            print("🤖 Answer:")
            # Format the answer with proper indentation and text wrapping
            formatted_answer = format_answer(answer)
            print(formatted_answer)
        else:
            print("❌ Sorry, I couldn't generate an answer.")

if __name__ == "__main__":
    main()