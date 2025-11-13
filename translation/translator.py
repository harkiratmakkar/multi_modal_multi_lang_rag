from translation.constants import LANG_MAP, MARIAN_MODELS, UNDEFINED_LANGUAGE_TAG, LANGUAGE_CONFIDENCE_THRESHOLD
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langdetect import detect_langs
from transformers import MarianMTModel, MarianTokenizer, pipeline
from langdetect import detect_langs

class Translator:
    def __init__(self):
        self.model_id = "facebook/nllb-200-distilled-600M"
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.lang_map = LANG_MAP
        self.nllb_pipe = pipeline("translation", model=self.model, tokenizer=self.tokenizer)
        self.marian_models = MARIAN_MODELS
    
    def translate(self, text: str, src_lang: str = None, tgt_lang: str = "en", translation_type: str = "nllb") -> str:
        if translation_type == "nllb":
            return self._translate_using_nllb(text, src_lang, tgt_lang)
        elif translation_type == "marian":
            if tgt_lang != 'en':
                print("Target language must be English for Marian. Falling back to using nllb instead.")
                return self._translate_using_nllb(text, src_lang, tgt_lang)
            return self._translate_using_marian(text, src_lang, tgt_lang)
        else:
            raise ValueError(f"Invalid translation type: {translation_type}")
    def get_lang_tag(self, text:str, detection_model: str = "langdetect") -> str:
        if detection_model == "langdetect":
            return self._detect_langs_langdetect(text)
        else:
            print(f"Invalid detection model: {detection_model}. For now only langdetect is supported. Falling back to using langdetect instead.")
            return self._detect_langs_langdetect(text)
        
    def _detect_langs_langdetect(self, text: str) -> str:
        try:
            guesses = detect_langs(text)
            lang, prob = str(guesses[0]).split(":")
            return lang if float(prob) >= LANGUAGE_CONFIDENCE_THRESHOLD else UNDEFINED_LANGUAGE_TAG
        except Exception:
            return UNDEFINED_LANGUAGE_TAG
    def _translate_using_nllb(self, text: str, src_lang: str = None, tgt_lang: str = "en") -> str:
        if not text.strip():
            return text

        # Auto-map langdetect code if provided
        if src_lang in self.lang_map:
            src_tag = self.lang_map[src_lang]
        else:
            raise ValueError(f"Invalid source language: {src_lang}")

        tgt_tag = self.lang_map[tgt_lang]
        if src_tag == tgt_tag:
            return text  # already English

        result = self.nllb_pipe(
            text,
            src_lang=src_tag,
            tgt_lang=tgt_tag,
            max_length=512,
        )[0]["translation_text"]
        
        return result
    
    def _translate_using_marian(self, text: str, src_lang: str = None, tgt_lang: str = "en") -> str:
        model_id = self.marian_models.get(src_lang)
        
        if not model_id:
            print(f"No Marian model found for source language: {src_lang}. Falling back to using nllb instead.")
            return self._translate_using_nllb(text, src_lang, tgt_lang)
        
        tokenizer = MarianTokenizer.from_pretrained(model_id)
        model = MarianMTModel.from_pretrained(model_id)
        pipe = pipeline("translation", model=model, tokenizer=tokenizer, src_lang=src_lang, tgt_lang="en")
        result = pipe(text, max_length=512)[0]["translation_text"]
        return result
        