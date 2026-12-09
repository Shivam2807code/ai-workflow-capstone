from flask import Flask, request, jsonify
from src.model import train_and_select_model, predict_revenue

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200


@app.route("/train", methods=["POST"])
def train():
    payload = request.get_json(silent=True) or {}
    data_path = payload.get("data_path", "data/clean_revenue.csv")
    artifact = train_and_select_model(data_path=data_path)
    return (
        jsonify(
            {
                "status": "trained",
                "selected_model": artifact["model_name"],
                "rmse": artifact["rmse"],
            }
        ),
        200,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    country = request.args.get("country") or payload.get("country", "all")
    lag_7d = float(payload.get("lag_7d", 1000.0))
    lag_14d = float(payload.get("lag_14d", 2000.0))
    lag_30d = float(payload.get("lag_30d", 4500.0))
    views = int(payload.get("views", 500))

    result = predict_revenue(
        country=country,
        lag_7d=lag_7d,
        lag_14d=lag_14d,
        lag_30d=lag_30d,
        views=views,
    )
    return jsonify(result), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
