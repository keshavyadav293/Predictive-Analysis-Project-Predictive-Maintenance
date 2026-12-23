cd "D:\Downloads_till date\predictive-maintenance"
uv venv --managed-python --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt "scikit-learn==1.7.2"

.\.venv\Scripts\python.exe app.py