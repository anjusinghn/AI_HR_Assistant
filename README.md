# AI HR Assistant

A small AI HR Assistant project I built while learning LangChain, RAG, FAISS, embeddings, and tool-calling agents.

The idea is simple: the assistant can answer HR-related questions using company documents and also handle basic recruitment tasks like resume extraction, eligibility checking, experience calculation, and interview question generation.

## What It Can Do

* Answer company policy questions using HR documents
* Search documents like employee handbook, leave policy, and job description
* Extract candidate details from resume text
* Calculate years of experience
* Check candidate eligibility based on required skills
* Generate interview questions based on a skill
* Use a local LLM through Ollama

## Tech Stack

* Python
* LangChain
* Ollama
* Qwen 2.5
* Nomic Embed Text
* FAISS
* Pydantic

## Main Concepts Used

* RAG
* Embeddings
* Vector database
* Tool calling
* Structured output
* Prompt engineering

## Project Structure

```text
AI_HR_Assistant/
│
├── app.py
├── vector_db.py
├── documents/
│   ├── employeeHandBook.txt
│   ├── leavePolicy.txt
│   └── pythonDeveloperJD.txt
├── requirements.txt
├── README.md
└── .gitignore
```

## How It Works

First, the documents are loaded and split into smaller chunks. These chunks are converted into embeddings using `nomic-embed-text` and stored in a FAISS vector database.

When a user asks a company-policy question, the assistant searches the FAISS database, retrieves the most relevant document chunks, and passes them as context to the LLM. The LLM then generates an answer based on that context.

For resume-related inputs, the assistant uses structured output to extract details like name, experience, and skills.

## How to Run

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Pull the required Ollama models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Create the vector database:

```bash
py vector_db.py
```

Run the assistant:

```bash
py app.py
```
