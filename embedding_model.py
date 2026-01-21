# embedding_model.py
from sentence_transformers import SentenceTransformer

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(
            "intfloat/multilingual-e5-small",
            device="cpu"   # INT8 works best on CPU
        )
    return _model

# Global model instance for backward compatibility
EMBED_MODEL = get_model()