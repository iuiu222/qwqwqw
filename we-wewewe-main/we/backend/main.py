import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from search_engine import SearchEngine
from dotenv import load_dotenv
import shutil

load_dotenv()

app = FastAPI(title="智能语义搜索API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

search_engine = SearchEngine()

DATA_DIR = os.getenv("DATA_DIR", "./frontend/data")

class SearchRequest(BaseModel):
    query: str
    k: Optional[int] = 3

class SearchResponse(BaseModel):
    answer: str
    sources: List[dict]
    query: str

class SemanticSearchResponse(BaseModel):
    results: List[dict]
    query: str

@app.on_event("startup")
async def startup_event():
    search_engine.initialize(DATA_DIR)

@app.get("/")
async def root():
    return {"message": "智能语义搜索API服务已启动"}

@app.post("/api/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    try:
        result = search_engine.search(request.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/semantic_search", response_model=SemanticSearchResponse)
async def semantic_search(request: SearchRequest):
    try:
        results = search_engine.semantic_search(request.query, request.k)
        return {"results": results, "query": request.query}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    allowed_extensions = [".txt", ".pdf", ".docx"]
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型，支持: {allowed_extensions}")
    
    try:
        file_path = os.path.join(DATA_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        search_engine.initialize(DATA_DIR)
        return {"message": "文件上传成功并已重新索引", "filename": file.filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/files")
async def list_files():
    try:
        files = []
        if os.path.exists(DATA_DIR):
            for filename in os.listdir(DATA_DIR):
                filepath = os.path.join(DATA_DIR, filename)
                if os.path.isfile(filepath):
                    files.append({
                        "name": filename,
                        "size": os.path.getsize(filepath)
                    })
        return {"files": files}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/files/{filename}")
async def delete_file(filename: str):
    try:
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.exists(filepath):
            os.remove(filepath)
            search_engine.initialize(DATA_DIR)
            return {"message": "文件删除成功并已重新索引"}
        else:
            raise HTTPException(status_code=404, detail="文件不存在")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/reindex")
async def reindex():
    try:
        search_engine.initialize(DATA_DIR)
        return {"message": "重新索引完成"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
