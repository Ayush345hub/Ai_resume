import os
from pathlib import Path

import fitz
import requests

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from werkzeug.utils import secure_filename


# Load environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(str(BASE_DIR / ".env"), override=True)

API_KEY = os.getenv("GEMINI_API_KEY")

# Flask configuration
app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Gemini REST API
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/"
    "v1beta/models/gemini-2.5-flash:generateContent"
)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Resume analysis
@app.route("/analyze", methods=["POST"])
def analyze_resume():

    try:
        # Check API key
        if not API_KEY:
            return jsonify({
                "error": "Gemini API key not found in .env"
            }), 500

        # Check uploaded file
        if "resume" not in request.files:
            return jsonify({
                "error": "Please upload your resume."
            }), 400

        file = request.files["resume"]

        if not file or not file.filename:
            return jsonify({
                "error": "No resume selected."
            }), 400

        filename = secure_filename(file.filename)

        if not filename.lower().endswith(".pdf"):
            return jsonify({
                "error": "Please upload a PDF file."
            }), 400

        # Get target job role
        job_role = request.form.get("job_role", "").strip()

        if not job_role:
            return jsonify({
                "error": "Please enter a target job role."
            }), 400

        # Extract PDF text
        pdf_data = file.read()

        pdf_document = fitz.open(
            stream=pdf_data,
            filetype="pdf"
        )

        resume_text = ""

        for page in pdf_document:
            resume_text += page.get_text()

        pdf_document.close()

        if not resume_text.strip():
            return jsonify({
                "error": "No readable text found in this PDF."
            }), 400

        # Prepare Gemini prompt
        prompt = """
You are an expert professional resume analyst.

Analyze the following resume for the target job role.

Target Job Role: {}

Resume Content:
{}

Provide your analysis in these sections:

1. Resume Match Score (0-100)
2. Candidate Summary
3. Skills Found
4. Missing Skills
5. Experience Analysis
6. Resume Strengths
7. Resume Weaknesses
8. Improvement Suggestions
9. Final Recommendation

Use simple, clear and professional language.
Do not invent candidate qualifications.
""".format(job_role, resume_text[:20000])

        # Send request to Gemini
        headers = {
            "Content-Type": "application/json"
        }

        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": prompt
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.4,
                "maxOutputTokens": 2048
            }
        }

        response = requests.post(
            GEMINI_URL,
            params={"key": API_KEY},
            headers=headers,
            json=payload,
            timeout=90
        )

        # Check Gemini response
        if response.status_code != 200:
            return jsonify({
                "error": "Gemini API error: {}".format(
                    response.text[:1000]
                )
            }), 502

        result = response.json()

        candidates = result.get("candidates", [])

        if not candidates:
            return jsonify({
                "error": "Gemini did not return an analysis."
            }), 502

        analysis = (
            candidates[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )

        if not analysis:
            return jsonify({
                "error": "Empty analysis received from Gemini."
            }), 502

        return jsonify({
            "success": True,
            "analysis": analysis
        })

    except Exception as error:
        app.logger.exception("Resume analysis failed")

        return jsonify({
            "error": "Analysis failed: {}".format(str(error))
        }), 500


# File size error
@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "File is too large. Maximum size is 5 MB."
    }), 413


# Start application
if __name__ == "__main__":
    app.run(debug=True)