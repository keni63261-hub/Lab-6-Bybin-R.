from fastapi import FastAPI, Request, Form, Body
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from model_utils import predict_iris
from datetime import datetime

app = FastAPI(title="Iris Classifier")
templates = Jinja2Templates(directory="templates")
@app.post("/", response_class=HTMLResponse)
async def predict(
        request: Request,
        sepal_length: float = Form(...),
        sepal_width: float = Form(...),
        petal_length: float = Form(...),
        petal_width: float = Form(...)
):
    features = [sepal_length, sepal_width, petal_length, petal_width]

    try:
        prediction = predict_iris(features)
        error = None
    except Exception as e:
        prediction = None
        error = str(e)

    # Сохраняем введённые данные в файл
    with open("data.txt", "a", encoding="utf-8") as f:
        f.write(
            f"{datetime.now().isoformat()} | "
            f"sepal_length={sepal_length}, sepal_width={sepal_width}, "
            f"petal_length={petal_length}, petal_width={petal_width} | "
            f"prediction={prediction}\n"
        )

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": prediction,
            "error": error,
            "sepal_length": sepal_length,
            "sepal_width": sepal_width,
            "petal_length": petal_length,
            "petal_width": petal_width
        }
    )