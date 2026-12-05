import io
import json
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from google import genai
from google.genai import types
from PIL import Image
from pypdf import PdfReader

app = FastAPI(title="Qo‘lyozmaAI")

PROMPT = """
Siz tarixiy qo'lyozmalar (arab va nasta'liq yozuvlari, forsiy/turkiy/eski o'zbek matnlari) bo'yicha mutaxassissiz.
Yuklangan qo'lyozma sahifasini diqqat bilan o'qing va faqat quyidagi JSON formatda javob qaytaring:
{
  "arabic_text": "Qo'lyozmadagi asl arab/nasta'liq matn",
  "transliteration": "Lotin alifbosidagi o'qilishi (transliteratsiyasi)",
  "translation": "Zamonaviy o'zbek tilidagi qisqa va aniq tarjimasi",
  "glossary": [
    {
      "word": "Qiyin yoki tarixiy so'z",
      "meaning": "So'zning ma'nosi va qisqacha izohi"
    }
  ]
}
Agar biror qism noaniq bo'lsa, taxminiy o'qilishini [...] belgisi bilan ko'rsating. Javob faqat to'g'ri JSON bo'lsin.
"""


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Serverda GEMINI_API_KEY sozlanmagan. Render Environment Variables bo'limiga qo'shing.",
        )
    return genai.Client(api_key=api_key)


def extract_pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages_text.append(f"--- {idx}-bet ---\n{txt}")
    return "\n\n".join(pages_text)


@app.get("/", response_class=HTMLResponse)
async def serve_home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/analyze")
async def analyze_manuscript(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Fayl bo'sh.")

    filename = (file.filename or "").lower()
    content_type = (file.content_type or "").lower()
    client = get_gemini_client()
    contents = []

    if content_type.startswith("image/") or filename.endswith(
        (".png", ".jpg", ".jpeg", ".webp")
    ):
        try:
            image = Image.open(io.BytesIO(content))
            contents.append(image)
        except Exception:
            raise HTTPException(status_code=400, detail="Rasm faylini o'qib bo'lmadi.")
    elif content_type == "application/pdf" or filename.endswith(".pdf"):
        extracted_text = extract_pdf_text(content)
        if extracted_text:
            contents.append(
                f"Quyida PDF fayldan olingan matn berilgan:\n\n{extracted_text}"
            )
        else:
            contents.append(
                types.Part.from_bytes(data=content, mime_type="application/pdf")
            )
    else:
        raise HTTPException(
            status_code=400,
            detail="Faqat rasm (JPG, PNG, WEBP) yoki PDF fayl yuklang.",
        )

    contents.append(PROMPT)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    raw_text = (response.text or "").strip()
    try:
        parsed = json.loads(raw_text)
        return JSONResponse(content=parsed)
    except json.JSONDecodeError:
        return JSONResponse(
            content={
                "arabic_text": "",
                "transliteration": raw_text,
                "translation": "",
                "glossary": [],
            }
      )
      
