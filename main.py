"""
main.py

Flask app: upload resumes + a job description, get back a ranked list with
matched/missing skills, a weighted ATS score, a score breakdown, and a
short explanation per resume.

Pipeline (see skill_extraction.py and scoring.py for details):
  1. Extract JD skills dynamically from the job description text.
  2. For each resume: extract text (file_parsing.py), extract its skills,
     score it against the JD skill set + several relevance signals.
  3. Sort by ats_score, return clean JSON (and still render the HTML
     table for the existing frontend, so nothing on the UI side breaks).
"""

import os
from flask import Flask, render_template, request, jsonify

from file_parsing import extract_text
from skill_extraction import extract_skills
from scoring import score_resume

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _rank_resumes(job_desc: str, files):
    """Core ranking logic shared by the HTML route and the JSON API route."""
    jd_skills = extract_skills(job_desc)

    results = []
    for file in files:
        filename = file.filename
        ext = os.path.splitext(filename)[1].lower()

        if ext not in ALLOWED_EXTENSIONS:
            results.append({
                "filename": filename,
                "error": f"Unsupported file type '{ext}'.",
            })
            continue

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        try:
            file.save(filepath)
        except Exception as e:
            results.append({"filename": filename, "error": f"Could not save file: {e}"})
            continue

        resume_text, warning = extract_text(filepath)

        if not resume_text or not resume_text.strip():
            results.append({
                "filename": filename,
                "error": warning or "No readable text found in this file.",
            })
            continue

        result = score_resume(job_desc, resume_text, jd_skills)
        result["filename"] = filename
        if warning:
            result["warning"] = warning
        results.append(result)

    # Successfully-scored resumes first, ranked by ats_score descending;
    # errored files pushed to the end so the ranking itself stays clean.
    scored = [r for r in results if "ats_score" in r]
    errored = [r for r in results if "ats_score" not in r]
    scored.sort(key=lambda r: r["ats_score"], reverse=True)

    return {
        "extracted_jd_skills": sorted(jd_skills),
        "ranked_resumes": scored,
        "failed_files": errored,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    ranked_resumes = []
    extracted_jd_skills = []
    failed_files = []

    if request.method == "POST":
        job_desc = request.form.get("job_desc", "").strip()
        files = request.files.getlist("resumes")

        if not job_desc:
            return render_template(
                "index.html", ranked_resumes=[], error="Job description is required."
            )
        if not files or all(f.filename == "" for f in files):
            return render_template(
                "index.html", ranked_resumes=[], error="Please upload at least one resume."
            )

        output = _rank_resumes(job_desc, files)
        ranked_resumes = output["ranked_resumes"]
        extracted_jd_skills = output["extracted_jd_skills"]
        failed_files = output["failed_files"]

    return render_template(
        "index.html",
        ranked_resumes=ranked_resumes,
        extracted_jd_skills=extracted_jd_skills,
        failed_files=failed_files,
    )


@app.route("/api/rank", methods=["POST"])
def api_rank():
    """Clean JSON endpoint -- same pipeline, no HTML."""
    job_desc = request.form.get("job_desc", "").strip()
    files = request.files.getlist("resumes")

    if not job_desc:
        return jsonify({"error": "job_desc is required"}), 400
    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "At least one resume file is required"}), 400

    output = _rank_resumes(job_desc, files)
    return jsonify(output), 200


if __name__ == "__main__":
    # debug=False for anything other than local development -- flip via env var
    app.run(debug=os.environ.get("FLASK_DEBUG", "false").lower() == "true")
