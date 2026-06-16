import os 
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

documents=[]
for file in os.listdir("documents"):
    path=os.path.join("documents",file)
    loader=TextLoader(path)
    docs=loader.load()
    documents.extend(docs)
print(f"Total documents loaded: {len(documents)}")

# Split the documents into smaller chunks

splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,chunk_overlap=50
)

chunk=splitter.split_documents(documents)
print(f"Created {len(chunk)} chunks from the documents")

# Create embeddings for the chunks

embedding=OllamaEmbeddings(model="nomic-embed-text")

vector_db=FAISS.from_documents(chunk,embedding)
vector_db.save_local("hr_vector_db")

print("Vector databases is created")

