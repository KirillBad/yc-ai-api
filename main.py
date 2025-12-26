import os
import base64
import httpx
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Config
YC_API_KEY = os.getenv("YC_API_KEY")
YC_IAM_TOKEN = os.getenv("YC_IAM_TOKEN")
YC_FOLDER_ID = os.getenv("YC_FOLDER_ID")


def get_auth_header():
    if YC_API_KEY:
        return {"Authorization": f"Api-Key {YC_API_KEY}"}
    return {"Authorization": f"Bearer {YC_IAM_TOKEN}"}


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# --- 1. SpeechKit (TTS) ---
class TTSRequest(BaseModel):
    text: str


@app.post("/api/speechkit/synthesize")
async def synthesize(req: TTSRequest):
    url = "https://tts.api.cloud.yandex.net/speech/v1/tts:synthesize"
    data = {
        "text": req.text,
        "lang": "ru-RU",
        "voice": "filipp",
        "format": "mp3",
        "folderId": YC_FOLDER_ID,
    }

    async def audio_generator():
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST", url, headers=get_auth_header(), data=data
            ) as response:
                if response.is_error:
                    # In a streaming response, we can't easily return JSON error, 
                    # but we can yield the error text so the user hears/sees it in the file
                    error_msg = await response.read()
                    yield error_msg
                    return
                async for chunk in response.aiter_bytes():
                    yield chunk

    return StreamingResponse(audio_generator(), media_type="audio/mpeg")


# --- 2. Translate ---
class TranslateRequest(BaseModel):
    text: str


@app.post("/api/translate")
async def translate(req: TranslateRequest):
    url = "https://translate.api.cloud.yandex.net/translate/v2/translate"
    body = {"folderId": YC_FOLDER_ID, "texts": [req.text], "targetLanguageCode": "ru"}

    async with httpx.AsyncClient() as client:
        response = await client.post(url, headers=get_auth_header(), json=body)
        
        if response.is_error:
            return {"error": response.text, "status": response.status_code}
            
        return {"result": response.json()["translations"][0]["text"]}


# --- 3. Vision ---
@app.post("/api/vision")
async def vision_analyze(file: UploadFile = File(...)):
    url = "https://vision.api.cloud.yandex.net/vision/v1/batchAnalyze"
    encoded_string = base64.b64encode(await file.read()).decode("utf-8")

    body = {
        "folderId": YC_FOLDER_ID,
        "analyze_specs": [
            {
                "content": encoded_string,
                "features": [
                    {
                        "type": "TEXT_DETECTION",
                        "text_detection_config": {"language_codes": ["*"]},
                    }
                ],
            }
        ],
    }

    async with httpx.AsyncClient(http2=False, timeout=60.0) as client:
        response = await client.post(url, headers=get_auth_header(), json=body)

    if response.is_error:
        return {"error": response.text, "status": response.status_code}

    result = response.json()
    full_text = []

    # Safe parsing without try-except block, trusting structure somewhat but checking existence
    results_list = result.get("results", [])
    if results_list:
        # Check if inner result has error
        if "error" in results_list[0]:
             return {"error": results_list[0]["error"]}

        feature_results = results_list[0].get("results", [])
        if feature_results:
             if "error" in feature_results[0]:
                 return {"error": feature_results[0]["error"]}
                 
             text_detection = feature_results[0].get("textDetection", {})
             for page in text_detection.get("pages", []):
                for block in page.get("blocks", []):
                    for line in block.get("lines", []):
                        line_text = " ".join(
                            [w.get("text", "") for w in line.get("words", [])]
                        )
                        full_text.append(line_text)

    return {"result": "\n".join(full_text) if full_text else "No text found"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)