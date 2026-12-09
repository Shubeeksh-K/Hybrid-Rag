"""Coordinate model initialization across Streamlit sessions."""
from threading import RLock

# Transformers' meta-weight initialization temporarily patches global PyTorch functions.
MODEL_LOAD_LOCK = RLock()
