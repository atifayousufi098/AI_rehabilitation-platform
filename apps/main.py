from fastapi import FastAPI
import uvicorn

app = FastAPI(
    docs_url="/swagger",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


@app.get("/")
def read_root():
    return {"status": "Backend gateway running"}


# اگر می‌خواهید هوش مصنوعی داده بفرستد، این مسیر را هم اضافه کنید
@app.post("/ai/predict")
def predict():
    return {"status": "Data received"}


if __name__ == "__main__":
    # با این دستور سرور بدون توقف کار می‌کند
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
