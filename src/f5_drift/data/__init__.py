"""Dataset adapters: turn public datasets into reference sets and text files.

These need pyarrow, huggingface_hub and librosa (``uv sync --extra data``; all are
already pulled in by f5-tts). The core (engine, synth) does not import this package.
"""
