# app.py
import os
from flask import Flask, render_template, request, redirect, url_for, jsonify
import fitz
import pandas as pd
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import json
from mistralai import Mistral

# ------------------ Config ------------------
app = Flask(__name__)
UPLOAD_FOLDER = os.path.join(os.getcwd(), "storage")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ------------------ Mistral API Setup ------------------
api_key = os.getenv("MISTRAL_API_KEY")
if not api_key:
    raise RuntimeError("MISTRAL_API_KEY not set in environment variables!")
client = Mistral(api_key=api_key)
model_name = "mistral-large-latest"

# ------------------ Helper Functions ------------------
def read_file_text(file_path):
    ext = file_path.lower().split(".")[-1]
    text = ""
    try:
        if ext == "pdf":
            with fitz.open(file_path) as pdf:
                for page in pdf:
                    text += page.get_text()
        elif ext == "txt":
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        elif ext == "csv":
            df = pd.read_csv(file_path)
            for _, row in df.iterrows():
                text += f"{row['tag']}, {row['amount']}, {row['date']}\n"
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
    return text

def ai_extract_data(text):
    if not text.strip():
        return []

    prompt = f"""
Extract financial data from the following text.
Return strictly a JSON array with objects containing: "tag" (string), "amount" (number), "date" (string).

Text:
{text}
"""
    data = []
    data_text = ""
    try:
        response = client.chat.complete(
            model=model_name,
            messages=[{"role": "user", "content": prompt}]
        )
        try:
            data_text = response.choices[0].message.content
        except AttributeError:
            data_text = response.choices[0].content

        data = json.loads(data_text)
        for item in data:
            item['amount'] = float(item['amount'])
    except Exception as e:
        print("AI extraction failed:", e)
        print("Raw AI output:", data_text)
        # fallback parser
        for line in text.splitlines():
            if ':' in line or ',' in line:
                try:
                    parts = line.replace(":", ",").split(",")
                    if len(parts) >= 3:
                        data.append({
                            "tag": parts[0].strip(),
                            "amount": float(parts[1].strip()),
                            "date": parts[2].strip()
                        })
                except:
                    continue
    return data

def generate_trend_chart(data):
    if not data:
        return None
    df = pd.DataFrame(data)
    if df.empty or 'tag' not in df.columns or 'amount' not in df.columns:
        return None
    try:
        chart = BytesIO()
        df_grouped = df.groupby('tag')['amount'].sum()
        df_grouped.plot(kind='bar', color='skyblue')
        plt.title("Expenditure by Tag")
        plt.ylabel("Amount")
        plt.tight_layout()
        plt.savefig(chart, format='png')
        plt.close()
        chart.seek(0)
        return base64.b64encode(chart.read()).decode()
    except Exception as e:
        print("Trend chart error:", e)
        return None

# ------------------ Routes ------------------
@app.route('/')
def home():
    return render_template("dashboard.html")

@app.route('/your_uploads', methods=['GET', 'POST'])
def uploads():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            file.save(os.path.join(app.config['UPLOAD_FOLDER'], file.filename))
            return redirect(url_for('uploads'))

    files = os.listdir(app.config['UPLOAD_FOLDER'])
    return render_template("uploads.html", files=files)

@app.route('/results')
def results():
    all_data = []
    for file in os.listdir(app.config['UPLOAD_FOLDER']):
        text = read_file_text(os.path.join(app.config['UPLOAD_FOLDER'], file))
        all_data.extend(ai_extract_data(text))
    return render_template("results.html", data=all_data)

@app.route('/trends')
def trends():
    all_data = []
    for file in os.listdir(app.config['UPLOAD_FOLDER']):
        text = read_file_text(os.path.join(app.config['UPLOAD_FOLDER'], file))
        all_data.extend(ai_extract_data(text))

    chart_base64 = generate_trend_chart(all_data)
    error_message = None if chart_base64 else "No data available to generate trends."
    return render_template("trends.html", chart=chart_base64, error=error_message)

@app.route('/suggestions')
def suggestions():
    all_data = []
    for file in os.listdir(app.config['UPLOAD_FOLDER']):
        text = read_file_text(os.path.join(app.config['UPLOAD_FOLDER'], file))
        all_data.extend(ai_extract_data(text))

    if not all_data:
        suggestion_text = "No uploaded financial data found."
    else:
        context_text = json.dumps(all_data, indent=2)[:2000]
        prompt = f"""
You are a helpful financial advisor. Here is the user's financial data:
{context_text}
Give practical suggestions to improve financial expenditure.
"""
        try:
            response = client.chat.complete(
                model=model_name,
                messages=[{"role":"user","content":prompt}]
            )
            try:
                suggestion_text = response.choices[0].message.content
            except AttributeError:
                suggestion_text = response.choices[0].content
        except:
            suggestion_text = "Could not generate suggestions at this time."
    return render_template("suggestions.html", suggestion=suggestion_text)

@app.route('/awareness')
def awareness():
    all_data = []
    for file in os.listdir(app.config['UPLOAD_FOLDER']):
        text = read_file_text(os.path.join(app.config['UPLOAD_FOLDER'], file))
        all_data.extend(ai_extract_data(text))

    if not all_data:
        lesson = "No uploaded financial data found."
    else:
        context_text = json.dumps(all_data, indent=2)[:2000]
        prompt = f"""
Generate a detailed and practical financial awareness lesson based on the user's financial data:
{context_text}
"""
        try:
            response = client.chat.complete(
                model=model_name,
                messages=[{"role":"user","content":prompt}]
            )
            try:
                lesson = response.choices[0].message.content
            except AttributeError:
                lesson = response.choices[0].content
        except:
            lesson = "Could not generate financial awareness at this time."

    return render_template("awareness.html", lesson=lesson)

@app.route('/chat', methods=['GET'])
def chat_page():
    return render_template("chat.html")

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get("message")
    if not user_message:
        return jsonify({"reply": "No message received."})

    all_data = []
    for file in os.listdir(app.config['UPLOAD_FOLDER']):
        text = read_file_text(os.path.join(app.config['UPLOAD_FOLDER'], file))
        all_data.extend(ai_extract_data(text))

    context_text = json.dumps(all_data, indent=2)[:2000] if all_data else ""
    prompt = f"""
You are a helpful financial assistant.
Here is structured financial data extracted from the user's uploaded files:
{context_text}
User asked: {user_message}
"""
    try:
        response = client.chat.complete(
            model=model_name,
            messages=[{"role":"user","content":prompt}]
        )
        try:
            ai_reply = response.choices[0].message.content
        except AttributeError:
            ai_reply = response.choices[0].content
    except:
        ai_reply = "Sorry, I could not process your request."

    return jsonify({"reply": ai_reply})

# ------------------ Run App ------------------
if __name__ == "__main__":
    app.run(debug=True)
