from translation.translator import Translator
from translation.constants import UNDEFINED_LANGUAGE_TAG
from index.index import Index
from PIL import Image
import os

async def text_to_image_service(payload:dict):
    """
    Takes a text query and finds the most relevant images.
    Handles multi-language support by translating non-English queries to English first.
    """
    query = payload["query"]
    k = payload["k"]

    # Figure out what language the user's query is in
    translator = Translator()
    input_lang_tag = translator.get_lang_tag(query)

    # Can't work with languages we don't recognize
    if input_lang_tag == UNDEFINED_LANGUAGE_TAG:
        raise ValueError("Input language is not supported")
    
    # Our search index works with English, so translate if needed
    if input_lang_tag != "en":
        query = translator.translate(query, src_lang=input_lang_tag, tgt_lang="en")

    # Search for images using the text query
    index = Index(index_path="./data/index", MODEL_ID="google/siglip-so400m-patch14-384", device="cpu")
    results = index.search(query=query, type="text", k=k)
    results_list = []
    
    # Build the response list and show the top result if we can find it
    for result in results:
        results_list.append({
            "rank": result["rank"],
            "image": result["id"]
        })
        # Quick preview of the best match - pop it up for the user
        if result['rank'] == 1:
            image_path = os.path.join("./data/images", result["id"])
            if os.path.exists(image_path):
                img = Image.open(image_path)
                img.show()
    
    return results_list

async def image_to_text_service(payload:dict):
    """
    Takes an image and finds the most relevant text captions.
    Can translate the results to a preferred language if requested.
    """
    image_path = payload["image_path"]
    k = payload["k"]
    # Default to English if no language preference is given
    preferred_language = payload.get("preferred_language", "en")

    # Search for matching text captions using the image
    index = Index(index_path="./data/index", MODEL_ID="google/siglip-so400m-patch14-384", device="cpu")
    results = index.search(query=image_path, type="image", k=k)
    results_list = []
    
    # Collect all the matching text results
    for result in results:
        results_list.append({
            "rank": result["rank"],
            "text": result["id"]
        })
    
    # Translate results if the user wants them in a different language
    if preferred_language != "en":
        translator = Translator()
        for result in results_list:
            result["text"] = translator.translate(result["text"], src_lang="en", tgt_lang=preferred_language)
            
    return results_list

async def build_indices_service(payload:dict):
    """
    Builds the search indices for both text and images.
    This needs to be run before we can do any searches.
    """
    index = Index(index_path="./data/index", MODEL_ID="google/siglip-so400m-patch14-384", device="cpu")
    # Create the text index from captions
    index.create_index(type="text", data_path="./data/captions/captions.json")
    # Create the image index from the images folder
    index.create_index(type="image", data_path="./data/images")
    return {"message": "Indices built successfully"}