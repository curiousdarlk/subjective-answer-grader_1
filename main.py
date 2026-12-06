from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import FileResponse
from pydantic import BaseModel
from grader import generate_key_points, grade_answer
from llm import check_key

app = FastAPI()

# PRIVACY: the user's API key arrives in the X-Gemini-Key header, is used for
# this one request, and is then discarded. Never log, print or save it.


def need_key(key):
    if not key or len(key.strip()) < 20:
        raise HTTPException(status_code=401, detail="Please enter your Gemini API key first.")
    return key.strip()


def clean(err, key):
    # Make sure the key can never leak through an error message
    return str(err).replace(key, "[key hidden]")


class KeyPoint(BaseModel):
    point: str
    weight: float


class KeyPointsReq(BaseModel):
    question: str


class GradeReq(BaseModel):
    question: str
    key_points: list[KeyPoint]
    answer: str
    total_marks: float


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/check")
def check(x_gemini_key: str | None = Header(default=None)):
    key = need_key(x_gemini_key)
    try:
        check_key(key)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=401, detail="That key was not accepted: " + clean(e, key)[:200])


@app.post("/keypoints")
def keypoints(req: KeyPointsReq, x_gemini_key: str | None = Header(default=None)):
    key = need_key(x_gemini_key)
    if len(req.question) > 2000:
        raise HTTPException(status_code=400, detail="Question is too long.")
    try:
        return {"key_points": generate_key_points(req.question, key)}
    except Exception as e:
        raise HTTPException(status_code=502, detail="AI error: " + clean(e, key))


@app.post("/grade")
def grade(req: GradeReq, x_gemini_key: str | None = Header(default=None)):
    key = need_key(x_gemini_key)
    if not req.key_points or req.total_marks <= 0:
        raise HTTPException(status_code=400, detail="Need key points and total marks.")
    if len(req.answer) > 15000:
        raise HTTPException(status_code=400, detail="Answer is too long.")
    try:
        return grade_answer(req.question, req.key_points, req.answer, req.total_marks, key)
    except Exception as e:
        raise HTTPException(status_code=502, detail="AI error: " + clean(e, key))
