@echo off
cd /d "%~dp0.."
call venv\Scripts\activate
pip install fpdf2 -q
python scripts\generate_interview_guide_pdf.py
if exist "docs\Bajaj_Finserv_Interview_Guide_Health_Insurance_Cross_Sell.pdf" (
    echo PDF created: docs\Bajaj_Finserv_Interview_Guide_Health_Insurance_Cross_Sell.pdf
    start "" "docs\Bajaj_Finserv_Interview_Guide_Health_Insurance_Cross_Sell.pdf"
) else (
    echo PDF generation failed. Open docs\interview_guide.html in Chrome and use Print - Save as PDF.
)
pause
