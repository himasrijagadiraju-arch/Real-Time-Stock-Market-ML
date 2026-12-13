import pandas as pd

class StockChatbot:

    def __init__(self):
        try:
            self.df = pd.read_csv("Outputs/final_ai_predictions.csv")
        except Exception:
            self.df = pd.DataFrame()

    def get_response(self, question):

        question = question.lower().strip()

        if self.df.empty:
            return "Prediction data is not available."

        latest = self.df.iloc[-1]

        if "hello" in question or "hi" in question:
            return "Hello! I am your AI Stock Market Assistant."

        elif "prediction" in question or "price" in question:
            return f"Latest predicted stock price is ${latest['Prediction']:.2f}"

        elif "confidence" in question:
            return f"Prediction confidence is {latest['Confidence']:.2f}%"

        elif "market" in question or "trend" in question:
            return f"Current market condition is {latest['MarketState']}."

        elif "buy" in question or "sell" in question or "hold" in question:
            return f"AI Recommendation: {latest['QR_Action']}"

        elif "summary" in question:
            return (
                f"Prediction: ${latest['Prediction']:.2f}\n"
                f"Confidence: {latest['Confidence']:.2f}%\n"
                f"Market: {latest['MarketState']}\n"
                f"Recommendation: {latest['QR_Action']}"
            )

        else:
            return (
                "I can answer questions about:\n"
                "- Prediction\n"
                "- Confidence\n"
                "- Market Trend\n"
                "- Buy / Sell / Hold\n"
                "- Summary"
            )

chatbot = StockChatbot()