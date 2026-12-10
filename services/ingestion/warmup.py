"""Build-time warm-up: download the tokenizer and OCR models into the image.

Runs once during `docker build` so containers start without network access and every
replica uses byte-identical model files.
"""

import os

from tokenizers import Tokenizer

path = os.environ["TOKENIZER_PATH"]
os.makedirs(os.path.dirname(path), exist_ok=True)
Tokenizer.from_pretrained("BAAI/bge-small-en-v1.5").save(path)
print("tokenizer saved to", path)

try:
    from rapidocr import RapidOCR
except ImportError:  # legacy package name
    from rapidocr_onnxruntime import RapidOCR
RapidOCR()
print("OCR models ready")
