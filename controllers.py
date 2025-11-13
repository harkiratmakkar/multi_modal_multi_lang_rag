# FastAPI imports for building our API endpoints
from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Optional
from PIL import Image
import io
from index.index import Index

# Service layer functions that handle the actual business logic
from services import text_to_image_service, image_to_text_service, build_indices_service

# Set up the router with a common prefix - all endpoints will be under /api/v1
router = APIRouter(prefix="/api/v1", tags=["api"])    
    
@router.post("/text-to-image")
async def text_to_image(payload:dict):
    """
    Search for images using a text query.
    
    - **query**: Text description to search for
    - **k**: Number of results to return (default: 5)
    """
    try:
        # Make sure we have a query - can't search without it!
        if "query" not in payload:
            raise ValueError("query is required")
        # Default to 2 results if the user doesn't specify how many they want
        if "k" not in payload:
            payload["k"] = 2
            
        return await text_to_image_service(payload)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@router.post("/build_indices")
async def build_indices(payload:dict):
    """
    Build the indices for the search engine.
    
    This endpoint rebuilds the search indices - useful when you've added new images
    or text data and need to update the searchable index.
    """
    try:
        return await build_indices_service(payload)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
    
@router.post("/image-to-text")
async def image_to_text(payload:dict):
    """
    Search for text using an image query.
    
    - **image_path**: Path to the image file to search with
    - **k**: Number of results to return (default: 2)
    """
    try:
        # Need an image path to search with - can't do reverse image search without an image!
        if "image_path" not in payload:
            raise ValueError("image_path is required")
        # Default to 2 results if not specified
        if "k" not in payload:
            payload["k"] = 2
        
        return await image_to_text_service(payload)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")