# preprocess.py
from __future__ import annotations
import re, unicodedata
from typing import Iterable, Tuple
from PIL import Image, ImageOps
import numpy as np
import torch
from preprocess.constants import _FANCY_QUOTES, _DASHES, _CONTROL_CHARS_RE, CLIP_MEAN, CLIP_STD

class Preprocess:
    def __init__(self):
        self.text_normalize_form = "NFC"
        self.text_to_lower = True
        self.text_collapse_whitespace = True
        self.text_strip = True
        self.text_max_chars = 256
        self.text_safe_ellipsis = True
        
        self.image_size = 384

    def preprocess_text(self, text: str) -> str:
        """
        A standard text preprocessor doing basic text cleanup.
        Args:
            text: The text to preprocess.
        Returns:
            The preprocessed text.
        """
        
        if not isinstance(text, str):
            raise ValueError("Expected a string.")

        s = unicodedata.normalize(self.text_normalize_form, text)

        # 2) Replace “fancy” punctuation -> ASCII
        for k, v in _FANCY_QUOTES.items():
            s = s.replace(k, v)
        for k, v in _DASHES.items():
            s = s.replace(k, v)

        # 3) Remove control characters (keep tabs/newlines out)
        s = _CONTROL_CHARS_RE.sub("", s)

        # 4) Normalize spaces
        # Replace non-breaking spaces with regular space first
        s = s.replace("\u00A0", " ")

        if self.text_collapse_whitespace:
            # Collapse any run of whitespace to a single space
            s = re.sub(r"\s+", " ", s)

        if self.text_strip:
            s = s.strip()

        if self.text_to_lower:
            s = s.lower()

        # 5) Truncate at a word boundary
        if self.text_max_chars and len(s) > self.text_max_chars:
            cut = s[:self.text_max_chars]
            # try to cut back to the last space to avoid chopping tokens
            space = cut.rfind(" ")
            if space >= self.text_max_chars * 0.6:  # don't over-shrink for single long token
                cut = cut[:space]
            s = cut + ("…" if self.text_safe_ellipsis else "")

        return s
    
    def preprocess_image(self, img: Image.Image) -> Image.Image:
        """
        A standard image preprocessor doing basic image cleanup.
        Args:
            img: The image to preprocess.
        Returns:
            The preprocessed image.
        """
    
        if not isinstance(img, Image.Image):
            raise TypeError("Expected a PIL.Image.Image")

        # Honor EXIF orientation and ensure RGB
        img = ImageOps.exif_transpose(img).convert("RGB")

        # Resize shortest edge to target, then center-crop square
        img = self._resize_shortest_edge(img)
        img = self._center_crop_square(img)

        # To float32 [0,1]
        arr = np.asarray(img).astype("float32") / 255.0  # HWC, RGB

        # Normalize
        arr = (arr - np.array(CLIP_MEAN, dtype="float32")) / np.array(CLIP_STD, dtype="float32")

        # Convert normalized array back to uint8 [0, 255] before converting to PIL Image
        orig_arr = (arr * np.array(CLIP_STD, dtype="float32")) + np.array(CLIP_MEAN, dtype="float32")
        orig_arr = np.clip(orig_arr * 255.0, 0, 255).astype("uint8")
        pil_image = Image.fromarray(orig_arr)
        return pil_image

    def _resize_shortest_edge(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == 0 or h == 0:
            raise ValueError("Invalid image with zero dimension.")
        scale = self.image_size / min(w, h)
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        return img.resize((new_w, new_h), resample=Image.BICUBIC)

    def _center_crop_square(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        left = int(round((w - self.image_size) / 2))
        top  = int(round((h - self.image_size) / 2))
        return img.crop((left, top, left + self.image_size, top + self.image_size))
    
