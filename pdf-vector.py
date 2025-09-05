import faiss
import PyPDF2
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

def pdf_to_vectors(pdf_path):
    print(f"📄 Reading PDF: {pdf_path}")
    with open(pdf_path, 'rb') as f:
        pdf_reader = PyPDF2.PdfReader(f)
        total_pages = len(pdf_reader.pages)
        page_texts = []
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            page_texts.append({'text': page_text, 'page_number': page_num + 1})
        text = ''.join([p['text'] for p in page_texts])

    print(f"📊 Total pages: {total_pages}")
    print(f"📊 Total text length: {len(text):,} characters")

    chunks = []
    chunk_metadata = []
    chunk_size = 500
    chunk_overlap = 100
    for i in range(0, len(text), chunk_size - chunk_overlap):
        chunk_text = text[i:i + chunk_size]
        chunks.append(chunk_text)
        estimated_page = min((i // (len(text) // total_pages)) + 1, total_pages)
        chunk_metadata.append({'start_pos': i, 'estimated_page': estimated_page})
    print(f"✂️  Created {len(chunks)} chunks")

    try:
        print("🔄 Loading Sentence Transformer model 'all-MiniLM-L6-v2'...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("🔄 Generating embeddings...")
        embeddings = model.encode(chunks, show_progress_bar=True)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

    print("🗂️  Creating FAISS index...")
    embeddings = np.array(embeddings)
    embedding_dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(embedding_dimension)
    index.add(embeddings.astype('float32'))

    print("💾 Saving to files...")
    faiss.write_index(index, "vectors.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump({'chunks': chunks, 'metadata': chunk_metadata, 'total_pages': total_pages}, f)
    print("✅ Vector database created successfully!")
    return embeddings, chunks

if __name__ == "__main__":
    pdf_file = "East_India_company.pdf"
    embeddings, chunks = pdf_to_vectors(pdf_file)
    if embeddings is not None:
        print("\n🎉 Setup complete! You can now run the Q&A program.")