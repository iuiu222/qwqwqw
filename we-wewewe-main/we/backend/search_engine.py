import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain import OpenAI, PromptTemplate
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
import docx2txt
from PyPDF2 import PdfReader

load_dotenv()

class SearchEngine:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        self.llm = OpenAI(
            model_name="gpt-3.5-turbo-instruct",
            temperature=0.7,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        self.vector_store = None
        self.index_path = os.getenv("FAISS_INDEX_PATH", "./faiss_index")
        
    def load_documents(self, data_dir: str) -> List:
        documents = []
        
        for filename in os.listdir(data_dir):
            filepath = os.path.join(data_dir, filename)
            try:
                if filename.endswith(".txt"):
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                        documents.append({"content": content, "source": filepath})
                elif filename.endswith(".pdf"):
                    reader = PdfReader(filepath)
                    content = ""
                    for page in reader.pages:
                        content += page.extract_text() or ""
                    documents.append({"content": content, "source": filepath})
                elif filename.endswith(".docx"):
                    content = docx2txt.process(filepath)
                    documents.append({"content": content, "source": filepath})
            except Exception as e:
                print(f"Error loading {filepath}: {e}")
        
        return documents
    
    def split_text(self, text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            if end < text_length:
                last_space = text.rfind(' ', start, end)
                if last_space != -1 and last_space > start:
                    end = last_space
            chunks.append(text[start:end])
            start = end - chunk_overlap
            if start < 0:
                start = 0
        
        return chunks
    
    def split_documents(self, documents: List) -> List:
        split_docs = []
        
        for doc in documents:
            chunks = self.split_text(doc["content"])
            for chunk in chunks:
                split_docs.append({"content": chunk, "source": doc["source"]})
        
        return split_docs
    
    def build_vector_store(self, documents: List):
        texts = [doc["content"] for doc in documents]
        metadatas = [{"source": doc["source"]} for doc in documents]
        self.vector_store = FAISS.from_texts(texts, self.embeddings, metadatas=metadatas)
        self.vector_store.save_local(self.index_path)
    
    def load_vector_store(self):
        if os.path.exists(self.index_path):
            self.vector_store = FAISS.load_local(
                self.index_path, 
                self.embeddings
            )
            return True
        return False
    
    def search(self, query: str) -> Dict[str, Any]:
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        docs = self.vector_store.similarity_search(query, k=3)
        
        context = ""
        sources = []
        for doc in docs:
            content = doc.page_content if hasattr(doc, 'page_content') else doc.content
            source = doc.metadata.get("source", "unknown") if hasattr(doc, 'metadata') else "unknown"
            context += content + "\n\n"
            sources.append({
                "source": source,
                "content": content[:200] + "..." if len(content) > 200 else content
            })
        
        prompt_template = """使用以下上下文来回答问题。如果不知道答案，就说不知道，不要编造答案。

上下文:
{context}

问题:
{question}

回答:"""
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        answer = self.llm(prompt.format(context=context, question=query))
        
        return {
            "answer": answer.strip(),
            "sources": sources,
            "query": query
        }
    
    def semantic_search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        docs = self.vector_store.similarity_search(query, k=k)
        
        results = []
        for doc in docs:
            content = doc.page_content if hasattr(doc, 'page_content') else doc.content
            source = doc.metadata.get("source", "unknown") if hasattr(doc, 'metadata') else "unknown"
            results.append({
                "score": doc.metadata.get("score", 0) if hasattr(doc, 'metadata') else 0,
                "source": source,
                "content": content
            })
        
        return results
    
    def initialize(self, data_dir: str = None):
        if self.load_vector_store():
            print("Loaded existing vector store")
        elif data_dir and os.path.exists(data_dir):
            docs = self.load_documents(data_dir)
            if docs:
                split_docs = self.split_documents(docs)
                self.build_vector_store(split_docs)
                print(f"Built vector store from {len(docs)} documents")
            else:
                print("No documents found in data directory")
        else:
            print("No existing vector store and no data directory provided")
        print("Search engine initialized")
