from fastapi import FastAPI
from controllers import router
import os
import faiss
import torch
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
faiss.omp_set_num_threads(1)
torch.set_num_threads(1)
app = FastAPI(
    title="Multi-Modal Multi-Lang API",
    description="API for multi-modal multi-language search",
    version="0.1.0"
)

# Include the router from controllers
app.include_router(router)

@app.get("/")
async def root():
    return {"message": "Multi-Modal Multi-Lang API is running"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

