import os
from PIL import Image
import numpy as np
import faiss
import json
from transformers import AutoProcessor, SiglipModel
import torch
import pathlib
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel

class Index:
    def __init__(self, index_path, MODEL_ID, device, RERANK_MODEL_ID="openai/clip-vit-large-patch14"):
        self.index_path = index_path
        self.supported_image_extensions = [".jpg", ".jpeg", ".png", ".webp"]
        
        # Load the main model for creating embeddings
        self.proc = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = SiglipModel.from_pretrained(MODEL_ID)
        self.device = torch.device(device)
        
        # Storage for vectors and IDs as we build the index
        self.image_vecs = []
        self.image_ids = []
        self.text_vecs = []
        self.text_ids = []
        
        # Fix some threading issues that can cause crashes
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        os.environ["OMP_NUM_THREADS"] = "1"
        faiss.omp_set_num_threads(1)
        torch.set_num_threads(1)
        
        # The actual search indices (will be created later)
        self.text_index = None
        self.image_index = None
        
        # Load a different model for reranking results (makes search more accurate)
        self.RERANK_MODEL_ID = RERANK_MODEL_ID
        self.rerank_proc = CLIPProcessor.from_pretrained(self.RERANK_MODEL_ID)
        self.rerank_model = CLIPModel.from_pretrained(self.RERANK_MODEL_ID).to(device).eval()
        

    def _create_text_index(self, texts_file_path):
        """
        Create a text index from a text file.
        Args:
            texts_file_path: The path to the text file.
        Returns:
            The text index.
        """
        # Check if the file exists
        if not os.path.exists(texts_file_path):
            raise FileNotFoundError(f"Text file not found: {texts_file_path}")
        
        # Only support JSON files for now
        if texts_file_path.endswith(".json"):
            texts = json.load(open(texts_file_path, "r"))
        else:
            raise ValueError(f"Invalid text file: {texts_file_path}. Should be a JSON file. Support to other formats will be added later.")
        
        for text_id, text in texts.items():
            text_inputs = self.proc(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
            with torch.no_grad():
                # Get the embedding vector
                txt_feat = self.model.get_text_features(**text_inputs)   
                # Normalize it so we can do similarity search
                v = F.normalize(txt_feat, p=2, dim=-1)  
                self.text_vecs.append(v)
                self.text_ids.append(text)
        
        # Stack all vectors into a matrix
        text_matrix = np.ascontiguousarray(np.vstack(self.text_vecs).astype("float32"))  
        dim = text_matrix.shape[1]
        
        # Create the search index using FAISS
        text_index = faiss.IndexFlatIP(dim)   
        text_index.add(text_matrix)
        self.text_index = text_index
        
        # Save everything to disk 
        faiss.write_index(text_index, os.path.join(self.index_path, "text.index"))
        json.dump({"ids": self.text_ids}, open(os.path.join(self.index_path, "text_map.json"), "w"), indent=2)
        print(f"Text index created successfully with {len(self.text_ids)} vectors and dimension {dim}")
        
    def _create_image_index(self, images_dir):
        """
        Create an image index from a directory of images.
        Args:
            images_dir: The directory containing the images.
        Returns:
            The image index.
        """
        # Check if directory exists
        if not os.path.exists(images_dir):
            raise FileNotFoundError(f"Images directory not found: {images_dir}")
        
        # Go through each file in the directory
        for file_name in os.listdir(images_dir):
            file_path = os.path.join(images_dir, file_name)
            file_extension = pathlib.Path(file_name).suffix
            
            # Only process image files we support
            if os.path.isfile(file_path) and file_extension in self.supported_image_extensions:
                # Load and convert image to RGB
                img = Image.open(file_path).convert("RGB")
                img_in = self.proc(images=img, return_tensors="pt")
                with torch.no_grad():
                    # Get the embedding vector for this image
                    img_feat = self.model.get_image_features(**img_in)   
                    # Normalize it
                    v = F.normalize(img_feat, p=2, dim=-1)       
                self.image_vecs.append(v)
                self.image_ids.append(file_name)   
        
        # Stack all vectors into a matrix
        image_matrix = np.ascontiguousarray(np.vstack(self.image_vecs).astype("float32"))  
        dim = image_matrix.shape[1]
        
        # Create the search index
        image_index = faiss.IndexFlatIP(dim)   
        image_index.add(image_matrix)
        self.image_index = image_index
        
        # Save to disk
        faiss.write_index(image_index, os.path.join(self.index_path, "image.index"))
        json.dump({"ids": self.image_ids}, open(os.path.join(self.index_path, "image_map.json"), "w"), indent=2)
        print(f"Image index created successfully with {len(self.image_ids)} vectors and dimension {dim}")

    # Simple wrapper to create either type of index
    def create_index(self, type: str, data_path: str):
        if type == "text":
            return self._create_text_index(data_path)
        elif type == "image":
            return self._create_image_index(data_path)
        else:
            raise ValueError(f"Invalid index type: {type}. Should be 'text' or 'image'.")

    # Main search function - does initial search then reranks if needed
    def search(self, query, type: str, k=5):
        if type == "text":
            results =  self._search_text(query, k)
            print(f"Results before reranking: {results}")
            results = self._rerank(results, query, type="text")
            print(f"Results after reranking: {results}")
        elif type == "image":
            results = self._search_image(query, k)
            print(f"Results before reranking: {results}")
            results = self._rerank(results, query, type="image")
            print(f"Results after reranking: {results}")
        else:
            raise ValueError(f"Invalid index type: {type}. Should be 'text' or 'image'.")
        return results
    
    # Search for images using a text query
    def _search_text(self, query, k=5):
        # Convert the text query into a vector
        inputs = self.proc(text=[query], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            qv = F.normalize(self.model.get_text_features(**inputs), p=2, dim=-1)
        # Convert to numpy for FAISS
        qv = qv.squeeze(0).cpu().numpy().astype("float32")[None, :]
        qv = np.ascontiguousarray(qv)
        
        # Load the image index if we haven't already
        if self.image_index is None and os.path.exists(os.path.join(self.index_path, "image.index")):
            self.image_index = faiss.read_index(os.path.join(self.index_path, "image.index"))
        else:
            raise ValueError("Image index not created. Please create the image index first.")
        
        # Load the image IDs mapping
        if len(self.image_ids) == 0 and os.path.exists(os.path.join(self.index_path, "image_map.json")):
            self.image_ids = json.load(open(os.path.join(self.index_path, "image_map.json"), "r"))["ids"]
        else:
            raise ValueError("Image IDs not loaded. Please load the image IDs first.")
        
        # Search for the k most similar images
        scores, idxs = self.image_index.search(qv, k)
        results = []
        for rank, (i, s) in enumerate(zip(idxs[0], scores[0]), 1): 
            results.append({"rank": rank, "id": self.image_ids[i], "score": s})
        return results

    # Search for text using an image query
    def _search_image(self, query, k=5):
        # Convert the image query into a vector
        inputs = self.proc(images=query, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            qv = F.normalize(self.model.get_image_features(**inputs), p=2, dim=-1)
        # Convert to numpy for FAISS
        qv = qv.squeeze(0).cpu().numpy().astype("float32")[None, :]
        qv = np.ascontiguousarray(qv)
        
        # Load the text index if we haven't already
        if self.text_index is None and os.path.exists(os.path.join(self.index_path, "text.index")):
            self.text_index = faiss.read_index(os.path.join(self.index_path, "text.index"))
        else:
            raise ValueError("Text index not created. Please create the text index first.")
        
        # Load the text IDs mapping
        if len(self.text_ids) == 0 and os.path.exists(os.path.join(self.index_path, "text_map.json")):
            self.text_ids = json.load(open(os.path.join(self.index_path, "text_map.json"), "r"))["ids"]
        else:
            raise ValueError("Text IDs not loaded. Please load the text IDs first.")
        
        # Search for the k most similar texts
        scores, idxs = self.text_index.search(qv, k)
        results = []
        
        for rank, (i, s) in enumerate(zip(idxs[0], scores[0]), 1):
            results.append({"rank": rank, "id": self.text_ids[i], "score": s})
        
        return results

    def _rerank(self, results: list[dict], query: str, type: str) -> list[dict]:
        should_rerank = self._should_rerank(results)
        if not should_rerank:
            print("No reranking needed.")
            return results
        else:
            print("Reranking needed.")
            if type == "text":
                imgs = []
                for result in results:
                    img_path = os.path.join("./data/images", result["id"])
                    if os.path.exists(img_path):
                        img = Image.open(img_path)
                        imgs.append(img)
                    else:
                        print(f"DEBUG: Image path does not exist: {img_path}")

                x_img = self.rerank_proc(images=imgs, return_tensors="pt", padding=True).to(self.device)
                x_txt = self.rerank_proc(text=[query], return_tensors="pt", padding=True, truncation=True).to(self.device)

                iv = F.normalize(self.rerank_model.get_image_features(**x_img), p=2, dim=-1)
                tv = F.normalize(self.rerank_model.get_text_features(**x_txt), p=2, dim=-1)

                sims = (iv @ tv.T).squeeze(1).cpu().tolist()

                rerank_scores = sims
                merged = []
                ann_scores = [result['score'] for result in results]
                img_ids = [result['id'] for result in results]
                for fid, a, r in zip(img_ids, ann_scores, rerank_scores):
                    final = 0.7 * r + 0.3 * a  # weighted blend (tune as needed)
                    merged.append({"file": fid, "ann": a, "rerank": r, "final": final})

                merged.sort(key=lambda x: x["final"], reverse=True)
                results = []
                for rank, result in enumerate(merged, 1):
                    results.append({"rank": rank, "id": result['file'], "score": result['final']})
                
                return results
        
            if type == "image":
                texts = []
                for result in results:
                    texts.append(result["id"])
                
                img_path = query
                img = Image.open(img_path)
                x_txt = self.rerank_proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
                x_img = self.rerank_proc(images=img, return_tensors="pt", padding=True).to(self.device)
                
                iv = F.normalize(self.rerank_model.get_image_features(**x_img), p=2, dim=-1)
                tv = F.normalize(self.rerank_model.get_text_features(**x_txt), p=2, dim=-1)
                
                sims = (iv @ tv.T).squeeze(1).cpu().tolist()

                rerank_scores = sims[0]
                merged = []
                ann_scores = [result['score'] for result in results]
                text_ids = [result['id'] for result in results]
                for fid, a, r in zip(text_ids, ann_scores, rerank_scores):
                    final = 0.7 * r + 0.3 * a  
                    merged.append({"id": fid, "ann": a, "rerank": r, "final": final})

                merged.sort(key=lambda x: x["final"], reverse=True)
                results = []
                for rank, result in enumerate(merged, 1):
                    results.append({"rank": rank, "id": result['id'], "score": result['final']})
                
                return results
            
    def _should_rerank(self, results: list[dict]) -> bool:
        """
        Decide whether to rerank based on closeness of top scores.
        Args:
            scores: list of ANN similarity scores (descending order).
            delta_threshold: threshold for triggering reranker.
        Returns:
            True if reranker should run.
        """
        for result in results:
            if result['rank'] == 1:
                top1_score = result['score']
            elif result['rank'] == 2:
                top2_score = result['score']
        delta = top1_score - top2_score
        rel_gap = delta / (abs(top1_score) + 1e-8)
        return rel_gap < 0.2
