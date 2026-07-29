# ResumeRanker_4117

ResumeRanker_4117 is a Flask-based web application that helps rank resumes against a job description. It extracts text from uploaded resumes in PDF, DOCX, and TXT formats, compares them with the provided job description, and generates a relevance score along with the most common matching keywords.

## Features

* Upload multiple resumes at once
* Supports `.pdf`, `.docx`, and `.txt` files
* Automatically extracts text from resumes
* Compares resume content with a job description
* Calculates a match score for each resume
* Displays the top matching keywords
* Ranks resumes from most relevant to least relevant
* Simple web interface built with Flask, HTML, and CSS

## How It Works

1. Upload one or more resumes.
2. Paste the job description.
3. The app extracts text from each resume.
4. It compares the resume text with the job description.
5. A match score is calculated.
6. Resumes are displayed in ranked order.

## Tech Stack

* **Backend:** Python, Flask
* **PDF Parsing:** PyPDF2
* **DOCX Parsing:** docx2txt
* **Frontend:** HTML, CSS
* **Other Python Modules:** os, re, collections

## Project Structure

```bash
ResumeRanker_4117/
├── templates/
│   └── index.html
├── file_parsing.py
├── scoring.py
├── skill_extraction.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/naveengowda11/ResumeRanker_4117.git
cd ResumeRanker_4117
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows**

```bash
venv\Scripts\activate
```

**macOS/Linux**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python main.py
```

Then open the browser and go to:

```bash
http://127.0.0.1:5000
```

## Example Output

| Rank | Resume Name   | Match % | Top Keywords                  |
| ---- | ------------- | ------- | ----------------------------- |
| 1    | resume_1.pdf  | 78%     | python, flask, api, sql, ml   |
| 2    | resume_2.docx | 62%     | data, pandas, excel, analysis |

## Future Improvements

* Add TF-IDF based scoring
* Add semantic similarity using BERT/SBERT
* Improve resume parsing accuracy
* Add download/export option for ranked results
* Add recruiter login and dashboard
* Improve UI for better user experience

## License

This project is licensed under the GPL-3.0 License.

## Author

**Naveen Kumar B**
B.E. Computer Science (Data Science Specialization)
