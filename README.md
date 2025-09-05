# Local RAG System

This is a personal, privacy-first AI project that allows you to "chat with your documents." It's a simple Retrieval-Augmented Generation (RAG) system built to run entirely on a local machine, ensuring your data never leaves your computer.

***

### Key Features 🔑

* **Offline Operation**: All processing—from document embedding to model generation—happens locally without an internet connection.
* **Privacy-Focused**: Your documents and data remain private and secure on your device.
* **Open-Source Stack**: Built using open-source tools for full control and flexibility.

***

### Technologies Used 💻

* **Ollama**: Used to run the **Phi-3** Large Language Model (LLM) locally.
* **Hugging Face**: Leveraged for **Sentence-Transformers** to convert PDF content into vector embeddings.
* **Faiss**: An efficient library for vector similarity search.
* **PyPDF2**: For reading and processing PDF files.
* **NumPy**: For numerical operations on data.

***

### How to Run the Project 🚀

These instructions will get a copy of the project up and running on your local machine.

1.  **Clone the Repository**:
    ```bash
    git clone [https://github.com/](https://github.com/)<Your-GitHub-Username>/<Your-Repo-Name>.git
    cd <Your-Repo-Name>
    ```

2.  **Install Dependencies**:
    This project requires a few Python libraries. It's highly recommended to use a virtual environment.
    ```bash
    # Create a virtual environment
    python -m venv venv
    # Activate the virtual environment
    # On Windows:
    .\venv\Scripts\activate
    # On macOS/Linux:
    source venv/bin/activate
    # Install dependencies
    pip install -r requirements.txt
    ```

3.  **Run Ollama**:
    Ensure the **Ollama server** is running in your terminal. You can use port 11435 to avoid conflicts.
    ```bash
    # For Windows Command Prompt
    set OLLAMA_HOST=0.0.0.0:11435
    ollama serve
    ```

4.  **Download the Phi-3 Model**:
    Once the server is running, download the Phi-3 model using the Ollama command line.
    ```bash
    ollama pull phi3
    ```

5.  **Run the Python Script**:
    Finally, execute your main Python script to start the RAG system.
    ```bash
    python your_main_script_name.py
    ```
    (Note: Replace `your_main_script_name.py` with the actual name(pdf-vector and question-vector of your main Python file.)
