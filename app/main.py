from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from app.generate import generate_melody_file, generate_mp3_file, generate_wav_file

app = FastAPI(title="AI Melody Generator", version="1.0.0")


class GenerateRequest(BaseModel):
    seed_notes: Optional[List[int]] = Field(
        default=None,
        description="Optional list of MIDI pitches, e.g. [60, 62, 64, 65]",
    )
    genre: Optional[str] = Field(default=None, description="Optional: pop, jazz, classical, edm, lofi")
    mood: Optional[str] = Field(default=None, description="Optional: happy, sad, calm")
    scale: Optional[str] = Field(default=None, description="Optional: C_major, A_minor, Pentatonic, etc.")
    generate_len: int = Field(default=64, ge=8, le=256)
    temperature: float = Field(default=1.0, ge=0.2, le=2.0)
    min_valid_notes: int = Field(default=16, ge=8, le=512)
    top_k: int = Field(default=0, ge=0, le=128, description="0 disables top-k")
    max_same_note_run: int = Field(default=4, ge=1, le=16)


class GenerateBatchRequest(GenerateRequest):
    batch_size: int = Field(default=5, ge=1, le=20)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
    <html>
      <head><title>AI Melody Generator</title></head>
      <body style=\"font-family: Arial; max-width: 700px; margin: 40px auto;\">
        <h2>AI Melody Generator</h2>
        <p>Open <a href=\"/demo\">/demo</a> for a simple UI, or POST JSON to <code>/generate</code>.</p>
      </body>
    </html>
    """


@app.get("/demo", response_class=HTMLResponse)
def demo_page() -> HTMLResponse:
    demo_file = Path("app/static/index.html")
    if not demo_file.exists():
        raise HTTPException(status_code=404, detail="Demo page not found")
    return HTMLResponse(demo_file.read_text(encoding="utf-8"))


def _generate_all_formats(req: GenerateRequest, suffix: str = "") -> dict:
    midi_path = generate_melody_file(
        seed_notes=req.seed_notes,
        genre=req.genre,
        mood=req.mood,
        scale=req.scale,
        output_path=f"models/generated{suffix}.mid",
        generate_len=req.generate_len,
        temperature=req.temperature,
        min_valid_notes=req.min_valid_notes,
        top_k=req.top_k,
        max_same_note_run=req.max_same_note_run,
    )
    wav_path = generate_wav_file(
        seed_notes=req.seed_notes,
        genre=req.genre,
        mood=req.mood,
        scale=req.scale,
        output_path=f"models/generated{suffix}.wav",
        generate_len=req.generate_len,
        temperature=req.temperature,
        min_valid_notes=req.min_valid_notes,
        top_k=req.top_k,
        max_same_note_run=req.max_same_note_run,
    )
    mp3_path = generate_mp3_file(
        seed_notes=req.seed_notes,
        genre=req.genre,
        mood=req.mood,
        scale=req.scale,
        output_path=f"models/generated{suffix}.mp3",
        generate_len=req.generate_len,
        temperature=req.temperature,
        min_valid_notes=req.min_valid_notes,
        top_k=req.top_k,
        max_same_note_run=req.max_same_note_run,
    )

    return {
        "midi_path": midi_path,
        "wav_path": wav_path,
        "mp3_path": mp3_path,
    }


@app.post("/generate")
def generate(req: GenerateRequest):
    try:
        paths = _generate_all_formats(req)
        return {
            "message": "Melody generated successfully",
            **paths,
            "download_midi_url": "/download/latest",
            "download_wav_url": "/download/latest/wav",
            "download_mp3_url": "/download/latest/mp3",
        }
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Model files not found. Train model first. Details: {str(e)}",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.post("/generate_batch")
def generate_batch(req: GenerateBatchRequest):
    try:
        items = []
        for i in range(req.batch_size):
            suffix = f"_{i + 1}"
            paths = _generate_all_formats(req, suffix=suffix)
            items.append(
                {
                    "index": i + 1,
                    **paths,
                    "download_midi_url": f"/download/batch/{i + 1}/midi",
                    "download_wav_url": f"/download/batch/{i + 1}/wav",
                    "download_mp3_url": f"/download/batch/{i + 1}/mp3",
                }
            )

        return {
            "message": "Batch generated successfully",
            "batch_size": req.batch_size,
            "items": items,
        }
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Model files not found. Train model first. Details: {str(e)}",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch generation failed: {str(e)}")


@app.get("/download/latest")
def download_latest_midi():
    midi_path = Path("models/generated.mid")
    if not midi_path.exists():
        raise HTTPException(status_code=404, detail="No generated MIDI found yet.")
    return FileResponse(path=str(midi_path), media_type="audio/midi", filename="generated.mid")


@app.get("/download/latest/wav")
def download_latest_wav():
    wav_path = Path("models/generated.wav")
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="No generated WAV found yet.")
    return FileResponse(path=str(wav_path), media_type="audio/wav", filename="generated.wav")


@app.get("/download/latest/mp3")
def download_latest_mp3():
    mp3_path = Path("models/generated.mp3")
    if not mp3_path.exists():
        raise HTTPException(status_code=404, detail="No generated MP3 found yet.")
    return FileResponse(path=str(mp3_path), media_type="audio/mpeg", filename="generated.mp3")


@app.get("/download/batch/{index}/midi")
def download_batch_midi(index: int):
    file_path = Path(f"models/generated_{index}.mid")
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Batch MIDI not found.")
    return FileResponse(path=str(file_path), media_type="audio/midi", filename=file_path.name)


@app.get("/download/batch/{index}/wav")
def download_batch_wav(index: int):
    file_path = Path(f"models/generated_{index}.wav")
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Batch WAV not found.")
    return FileResponse(path=str(file_path), media_type="audio/wav", filename=file_path.name)


@app.get("/download/batch/{index}/mp3")
def download_batch_mp3(index: int):
    file_path = Path(f"models/generated_{index}.mp3")
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Batch MP3 not found.")
    return FileResponse(path=str(file_path), media_type="audio/mpeg", filename=file_path.name)
