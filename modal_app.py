import modal

app = modal.App("whats-that-emotion")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .pip_install(
        "fastapi",
        "uvicorn",
        "python-multipart",
        "python-dotenv",
        "sentry-sdk",
        "numpy",
        "soundfile",
        "librosa",
        "matplotlib",
        "torch",
        "torchaudio",
        "transformers",
        "silero-vad",
        "demucs",
        "denoiser",
        "imageio-ffmpeg",
        "silero-vad",
        "onnxruntime",
    )
    .add_local_dir(".", remote_path="/app", ignore=[".venv", "__pycache__", "datasets", "logs", "training"])
)

@app.function(
    image=image,
    cpu=2.0,
    memory=8192,        
    timeout=300,  
    scaledown_window=300,
)
@modal.asgi_app()
def fastapi_app():
    import sys
    sys.path.insert(0, "/app")
    from server import app as web_app
    return web_app