# LiveLens (laptop version)
Select a region, turn the toggle ON, get a live "AI or not" score. Nothing is uploaded or saved.

## Modes
- image, text: Hugging Face models (downloaded on first ON, about 1 GB). Text also needs the Tesseract OCR program.
- voice: AASIST-L from github.com/clovaai/aasist (MIT). Weights are included in third_party/aasist, no download.
- video: image detector on frames + voice detector on the audio, fused (fusion.py). Weight 0.6 is an untuned guess.

## Run
1. Python 3.10+, then `pip install -r requirements.txt`
2. `python -m pytest -q`  (14 tests; the AASIST tests use the bundled weights)
3. `python app.py`

## Tested vs not tested
Tested: engine, voice chunking and scoring on real audio, video helpers, fusion.
NOT tested: the Tkinter window, the region overlay, audio capture (needs a sound device), the Hugging Face models.
NOT evaluated: accuracy of any detector. A 3-clip smoke test of AASIST-L flagged some real recordings as AI.
See the plan PDF for the evaluation process.

Third-party: third_party/aasist is from clovaai/aasist (MIT, NAVER Corp), see its LICENSE and NOTICE.
