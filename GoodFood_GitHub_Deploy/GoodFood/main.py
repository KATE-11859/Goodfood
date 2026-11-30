from __future__ import annotations

import base64
import json
import os
import hmac
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
# Load local .env files for development. Hosted platforms should use dashboard
# Environment Variables; secrets are never committed to the repository.
load_dotenv(BASE_DIR / ".env")
STATIC_DIR = BASE_DIR / "static"
DB_PATH = Path(os.getenv("DATABASE_PATH", str(BASE_DIR / "goodfood.db")))
MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_VIDEO_BYTES = 70 * 1024 * 1024
ALLOWED_IMAGES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_VIDEO = {"video/mp4", "video/quicktime", "video/webm", "video/x-matroska"}

app = FastAPI(title="GoodFood", version="1.1.0")


@app.middleware("http")
async def optional_basic_auth(request, call_next):
    """Protect the hosted preview with one shared password.

    Enable on hosted deployments with GOODFOOD_REQUIRE_AUTH=true.
    Local development remains open unless explicitly enabled.
    """
    if os.getenv("GOODFOOD_REQUIRE_AUTH", "false").lower() != "true":
        return await call_next(request)

    # A minimal, non-sensitive health check is available to the hosting provider.
    if request.url.path == "/healthz":
        return await call_next(request)

    expected_user = os.getenv("GOODFOOD_USERNAME", "")
    expected_password = os.getenv("GOODFOOD_PASSWORD", "")
    if not expected_user or not expected_password:
        return JSONResponse(
            status_code=503,
            content={"detail": "ระบบยังไม่ได้ตั้งค่า GOODFOOD_USERNAME และ GOODFOOD_PASSWORD"},
            headers={"Cache-Control": "no-store"},
        )

    supplied_user = supplied_password = ""
    authorization = request.headers.get("authorization", "")
    try:
        scheme, token = authorization.split(" ", 1)
        if scheme.lower() == "basic":
            decoded = base64.b64decode(token, validate=True).decode("utf-8")
            supplied_user, supplied_password = decoded.split(":", 1)
    except (ValueError, UnicodeDecodeError):
        pass

    valid_user = hmac.compare_digest(supplied_user, expected_user)
    valid_password = hmac.compare_digest(supplied_password, expected_password)
    if not (valid_user and valid_password):
        return Response(
            status_code=401,
            headers={
                "WWW-Authenticate": 'Basic realm="GoodFood Preview"',
                "Cache-Control": "no-store",
            },
        )
    return await call_next(request)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mode TEXT NOT NULL,
            title TEXT NOT NULL,
            input_summary TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS recipes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            ingredients TEXT NOT NULL,
            instructions TEXT NOT NULL DEFAULT '',
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )""")
        con.commit()


@app.on_event("startup")
def on_startup() -> None:
    init_db()


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def get_client():
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="ยังไม่ได้ตั้งค่า OPENAI_API_KEY กรุณาคัดลอกคีย์ที่สร้างจากหน้าตั้งค่า OpenAI Platform ไปใส่ในไฟล์ .env แล้วเริ่มเซิร์ฟเวอร์ใหม่",
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="ยังไม่ได้ติดตั้งแพ็กเกจ OpenAI SDK กรุณารัน pip install -r requirements.txt") from exc
    return OpenAI()


def save_analysis(mode: str, title: str, input_summary: str, result: dict[str, Any]) -> int:
    with db() as con:
        cur = con.execute(
            "INSERT INTO analyses(mode,title,input_summary,result_json,created_at) VALUES(?,?,?,?,?)",
            (mode, title, input_summary[:1500], json.dumps(result, ensure_ascii=False), now_iso()),
        )
        con.commit()
        return int(cur.lastrowid)


def response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return text
    # Defensive fallback for SDK response shapes.
    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for part in getattr(item, "content", []) or []:
            if getattr(part, "type", "") == "output_text":
                chunks.append(getattr(part, "text", ""))
    return "\n".join(chunks).strip()


def ask_model(prompt: str, images: list[tuple[str, str]] | None = None) -> dict[str, Any]:
    client = get_client()
    content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
    for data_url, label in images or []:
        content.append({"type": "input_text", "text": label})
        content.append({"type": "input_image", "image_url": data_url, "detail": "high"})
    try:
        response = client.responses.create(
            model=MODEL,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_object"}},
        )
        raw = response_text(response)
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Model response is not a JSON object")
        return parsed
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"ไม่สามารถวิเคราะห์ด้วย AI ได้: {str(exc)[:350]}") from exc


def clean_result(result: dict[str, Any]) -> dict[str, Any]:
    # Keep all values JSON serializable and prevent unexpectedly huge DB records.
    return json.loads(json.dumps(result, ensure_ascii=False, default=str))


class TasteRequest(BaseModel):
    ingredients: str = Field(min_length=3, max_length=12000)
    method: str = Field(default="", max_length=3000)
    target: str = Field(default="", max_length=1000)
    servings: str = Field(default="", max_length=100)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)


class RecipeRequest(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    ingredients: str = Field(min_length=1, max_length=12000)
    instructions: str = Field(default="", max_length=12000)
    notes: str = Field(default="", max_length=3000)


@app.get("/healthz")
def healthz() -> dict[str, bool]:
    """Public liveness endpoint for the hosting provider."""
    return {"ok": True}


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict[str, Any]:
    return {"ok": True, "api_key_configured": bool(os.getenv("OPENAI_API_KEY")), "model": MODEL}


@app.post("/api/analyze/taste")
def analyze_taste(payload: TasteRequest) -> dict[str, Any]:
    prompt = f"""คุณเป็นผู้ช่วยวิเคราะห์สูตรอาหาร ให้ประเมินรสชาติจากวัตถุดิบและวิธีทำที่ผู้ใช้ให้มาเท่านั้น ห้ามอ้างว่าชิมอาหารจริงแล้ว
ตอบเป็น JSON object ภาษาไทย โดยมี keys: title, taste_summary, taste_balance (object มี sweet/sour/salty/bitter/umami/spicy พร้อมคำอธิบายสั้น), strengths (array), possible_issues (array), adjustments (array), confidence (low/medium/high), assumptions (array)
ระบุว่ารสชาติเป็นการคาดการณ์ ไม่ใช่การชิมจริง หากไม่ทราบปริมาณวัตถุดิบให้ลดความมั่นใจและบอกสิ่งที่ต้องทราบเพิ่ม ห้ามเดาปริมาณหรือส่วนผสมที่ไม่มีข้อมูล

วัตถุดิบ/ปริมาณ:
{payload.ingredients}

วิธีทำ:
{payload.method or 'ไม่ได้ระบุ'}

รสชาติที่ต้องการ:
{payload.target or 'ให้ประเมินรสชาติจากสูตร'}

จำนวนที่ทำ:
{payload.servings or 'ไม่ได้ระบุ'}"""
    result = clean_result(ask_model(prompt))
    result["disclaimer"] = "เป็นการคาดการณ์จากสูตร ไม่ใช่การชิมอาหารจริง"
    record_id = save_analysis("taste", result.get("title", "วิเคราะห์รสชาติจากสูตร"), payload.ingredients, result)
    return {"id": record_id, "result": result}


async def read_image(file: UploadFile) -> tuple[str, str]:
    if file.content_type not in ALLOWED_IMAGES:
        raise HTTPException(status_code=400, detail=f"ไฟล์ {file.filename} ต้องเป็น JPG, PNG หรือ WEBP")
    raw = await file.read()
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="รูปต้องมีขนาดไม่เกิน 15 MB")
    mime = file.content_type or "image/jpeg"
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}", file.filename or "ภาพอุปกรณ์"


@app.post("/api/analyze/equipment")
async def analyze_equipment(
    files: list[UploadFile] = File(...),
    known_dimensions: str = Form(default=""),
    description: str = Form(default=""),
) -> dict[str, Any]:
    if not files or len(files) > 8:
        raise HTTPException(status_code=400, detail="กรุณาแนบภาพ 1–8 ภาพต่อครั้ง")
    images: list[tuple[str, str]] = []
    for index, file in enumerate(files, start=1):
        data_url, filename = await read_image(file)
        images.append((data_url, f"ภาพที่ {index}: {filename}"))
    prompt = f"""คุณเป็นผู้ช่วยประเมินความจุของภาชนะ/อุปกรณ์จากภาพอย่างระมัดระวัง
ตอบเป็น JSON object ภาษาไทยด้วย keys ต่อไปนี้:
- item_name (ชื่ออุปกรณ์)
- identifiable (true/false)
- confidence (low/medium/high)
- estimated_capacity_ml (ตัวเลขหรือ null)
- capacity_range_ml (ข้อความหรือ null)
- basis (เหตุผลและสิ่งที่มองเห็น)
- missing_information (array)
- needs_more_photos (true/false)
- next_photo_instruction (คำสั่งถ่ายภาพครั้งถัดไปแบบเฉพาะเจาะจง)
- questions (array)

กฎสำคัญ: ห้ามแต่งตัวเลขความจุจากภาพที่ไม่มีสเกลอ้างอิง ห้ามใช้ขนาดวัตถุทั่วไปเป็นหน่วยวัดโดยไม่ทราบขนาดจริง หากไม่มีไม้บรรทัด/สายวัด/ขนาดที่ผู้ใช้แจ้ง ให้ตั้ง confidence เป็น low, estimated_capacity_ml เป็น null และ needs_more_photos เป็น true หรือถามให้ผู้ใช้แจ้งขนาดจริงก่อน
ถ้ารูปยังไม่เห็นรูปทรงด้านในหรือความลึก ให้ขอภาพด้านข้างและภาพมองจากด้านบน หากยังไม่มีข้อมูลสเกลให้ขอถ่ายพร้อมไม้บรรทัดหน่วยเซนติเมตรข้างอุปกรณ์ หรือให้ผู้ใช้กรอกความกว้าง ยาว และลึก/สูงภายใน
หากข้อมูลมีสเกลและรูปทรงเพียงพอ ให้ประเมินเป็นช่วง ไม่แสดงความแม่นยำเกินจริง และบอกว่าเป็นค่าประมาณ ไม่ใช่การวัดมาตรฐาน
ห้ามวนขอภาพซ้ำโดยไม่บอกว่าขาดข้อมูลอะไร ต้องระบุคำแนะนำที่ทำได้จริงใน next_photo_instruction

รายละเอียดจากผู้ใช้: {description or 'ไม่ได้ระบุ'}
ขนาด/ข้อมูลอ้างอิงที่ผู้ใช้ทราบ: {known_dimensions or 'ไม่ได้ระบุ'}"""
    result = clean_result(ask_model(prompt, images))
    if result.get("confidence") not in {"low", "medium", "high"}:
        result["confidence"] = "low"
    if result.get("estimated_capacity_ml") is None and result.get("needs_more_photos") is False:
        result["needs_more_photos"] = True
        result["next_photo_instruction"] = result.get("next_photo_instruction") or "กรุณาถ่ายภาพพร้อมไม้บรรทัดหน่วยเซนติเมตร หรือกรอกขนาดภายในของภาชนะ"
    title = result.get("item_name") or "ประเมินความจุอุปกรณ์"
    record_id = save_analysis("equipment", title, description + " " + known_dimensions, result)
    return {"id": record_id, "result": result}


def extract_video_frames(path: str, duration_limit: int = 8) -> list[tuple[str, str]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="อ่านวิดีโอไม่ได้ กรุณาลองไฟล์ MP4 หรือ MOV")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if fps else 0
    if total <= 0:
        cap.release()
        raise HTTPException(status_code=400, detail="ไม่พบเฟรมในวิดีโอ")
    # Sample up to 8 frames from the full clip, avoiding a large video payload.
    count = min(duration_limit, max(1, int(duration) + 1))
    timestamps = [0.0] if count == 1 else [duration * i / (count - 1) for i in range(count)]
    frames: list[tuple[str, str]] = []
    for t in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        scale = min(1.0, 1280 / max(h, w))
        if scale < 1:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            continue
        data_url = "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")
        frames.append((data_url, f"เฟรมจากวิดีโอ ณ เวลาประมาณ {t:.1f} วินาที"))
    cap.release()
    if not frames:
        raise HTTPException(status_code=400, detail="ไม่สามารถดึงภาพจากวิดีโอได้")
    return frames


@app.post("/api/analyze/video")
async def analyze_video(file: UploadFile = File(...), context: str = Form(default="")) -> dict[str, Any]:
    if file.content_type not in ALLOWED_VIDEO:
        raise HTTPException(status_code=400, detail="รองรับไฟล์ MP4, MOV, WEBM หรือ MKV")
    raw = await file.read()
    if not raw or len(raw) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="วิดีโอต้องมีขนาดไม่เกิน 70 MB")
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        frames = extract_video_frames(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
    prompt = f"""คุณเป็นผู้ช่วยถอดสูตรอาหารจากคลิปวิดีโอ โดยดูจากเฟรมตัวอย่างตามลำดับเวลาเท่านั้น
ตอบ JSON ภาษาไทยด้วย keys: recipe_title, visible_ingredients (array ของชื่อและปริมาณโดยใส่ 'ไม่ทราบ' หากมองไม่เห็น), equipment (array), cooking_steps (array ตามลำดับ), estimated_taste, timing_or_temperature (array), uncertain_details (array), questions (array), confidence (low/medium/high)
ห้ามแต่งส่วนผสม ปริมาณ เวลา หรืออุณหภูมิที่มองไม่เห็น/ไม่ได้ระบุ ให้แยกสิ่งที่เห็นจริงออกจากการคาดเดาอย่างชัดเจน ถ้าเห็นไม่ครบ ให้เขียนว่าต้องการช่วงคลิปหรือภาพอะไรเพิ่ม
บริบทจากผู้ใช้: {context or 'ไม่มี'}"""
    result = clean_result(ask_model(prompt, frames))
    record_id = save_analysis("video", result.get("recipe_title", "ถอดสูตรจากวิดีโอ"), context, result)
    return {"id": record_id, "result": result, "frames_analyzed": len(frames)}


@app.post("/api/chat")
def chat(payload: ChatRequest) -> dict[str, Any]:
    with db() as con:
        rows = con.execute("SELECT name, ingredients, instructions, notes FROM recipes ORDER BY id DESC LIMIT 5").fetchall()
    saved_context = "\n".join(
        f"สูตร: {r['name']}\nวัตถุดิบ: {r['ingredients']}\nวิธีทำ: {r['instructions']}\nหมายเหตุ: {r['notes']}" for r in rows
    ) or "ยังไม่มีสูตรที่บันทึกไว้"
    prompt = f"""คุณคือ GoodFood ผู้ช่วยด้านสูตรอาหาร รสชาติ และการประเมินความจุอุปกรณ์ ตอบภาษาไทยเป็นมิตร กระชับ และชัดเจน
หากวิเคราะห์รสชาติ ให้ระบุว่าเป็นการคาดการณ์จากสูตร ไม่ใช่การชิมจริง
หากประเมินความจุจากรูป ให้ย้ำว่าต้องมีสเกลอ้างอิงหรือขนาดภายในก่อนระบุตัวเลขที่น่าเชื่อถือ
ห้ามแต่งข้อมูลที่ไม่มี และถามข้อมูลเพิ่มเฉพาะที่จำเป็น

สูตรที่ผู้ใช้บันทึกไว้:
{saved_context}

ข้อความผู้ใช้: {payload.message}"""
    try:
        response = get_client().responses.create(model=MODEL, input=prompt)
        answer = response_text(response)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"แชตบอตขัดข้อง: {str(exc)[:300]}") from exc
    result = {"answer": answer}
    record_id = save_analysis("chat", "แชตกับ GoodFood", payload.message, result)
    return {"id": record_id, **result}


@app.get("/api/history")
def history(limit: int = 30) -> list[dict[str, Any]]:
    limit = max(1, min(limit, 100))
    with db() as con:
        rows = con.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [
        {"id": r["id"], "mode": r["mode"], "title": r["title"], "input_summary": r["input_summary"],
         "result": json.loads(r["result_json"]), "created_at": r["created_at"]}
        for r in rows
    ]


@app.get("/api/recipes")
def recipes() -> list[dict[str, Any]]:
    with db() as con:
        rows = con.execute("SELECT * FROM recipes ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


@app.post("/api/recipes")
def add_recipe(payload: RecipeRequest) -> dict[str, Any]:
    with db() as con:
        cur = con.execute(
            "INSERT INTO recipes(name,ingredients,instructions,notes,created_at) VALUES(?,?,?,?,?)",
            (payload.name, payload.ingredients, payload.instructions, payload.notes, now_iso()),
        )
        con.commit()
        row = con.execute("SELECT * FROM recipes WHERE id=?", (cur.lastrowid,)).fetchone()
    return dict(row)


@app.delete("/api/recipes/{recipe_id}")
def delete_recipe(recipe_id: int) -> dict[str, bool]:
    with db() as con:
        cur = con.execute("DELETE FROM recipes WHERE id=?", (recipe_id,))
        con.commit()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="ไม่พบสูตรอาหารนี้")
    return {"deleted": True}


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc: Exception):
    # Avoid returning secrets or stack traces to the browser.
    return JSONResponse(status_code=500, content={"detail": "เกิดข้อผิดพลาดภายในระบบ กรุณาลองใหม่"})
