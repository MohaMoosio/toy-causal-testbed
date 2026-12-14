# Toy Causal Test Bed (CausAICA)

Interactive causal-discovery test bed built around a mini web-tension winding line.

## Install & Run
```bash
python -m venv .venv && .venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                                            # verify simulator, stability, truth, methods
python run_all.py                                 # run 20-seed benchmark, figures & REPORT_toy.md
streamlit run app.py                              # launch interactive app in your browser
```
