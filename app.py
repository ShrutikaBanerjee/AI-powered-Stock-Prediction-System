from flask import Flask, render_template, request
import stock

app = Flask(__name__)

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]

@app.route("/")
def home():
    return render_template("index.html", tickers=TICKERS)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        ticker = request.form["ticker"]
        start_date = request.form["start_date"]
        money = float(request.form["money"])
        invest_period = request.form["invest_period"]

        df = stock.get_stock_data(ticker, start_date)

        X, y = stock.prepare_features(df)
        rf, lr = stock.train_models(X, y)
        rf_pred, lr_pred = stock.predict_next_day(df, rf, lr)

        shares, future_value = stock.investment_analysis(df, money)

        plot_filename = stock.generate_plot(df, ticker)

        links = [
            {
                "name": "Groww",
                "type": "Stock Broker",
                "url": "https://groww.in"
            },
            {
                "name": "Zerodha",
                "type": "Stock Broker",
                "url": "https://zerodha.com"
            }
        ]

        return render_template(
            "index.html",
            success=True,
            ticker=ticker,
            start_date=start_date,
            money=money,
            invest_period=invest_period,
            rf_pred=rf_pred,
            lr_pred=lr_pred,
            shares=shares,
            future_value=future_value,
            plot_available=True,
            plot_filename=plot_filename,
            links=links,
            tickers=TICKERS
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=str(e),
            tickers=TICKERS
        )

if __name__ == "__main__":
    app.run(debug=True, port=8000)
