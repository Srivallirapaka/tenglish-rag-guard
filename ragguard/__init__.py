"""Finds hidden instructions in documents before a RAG tutor reads them."""
import os

# transformers looks online for optional add-on kernels each time a model switches between training and use.
# That costs up to half a minute per switch and is not needed here.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
