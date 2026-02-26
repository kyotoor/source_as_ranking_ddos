## Environmnet Setup
```bash 
git clone https://github.com/kyotoor/source_as_ranking_ddos.git
uv venv --python "$(cat .python-version)"
uv sync --frozen
```

## Sytem Run
Get API key from Cloudflare Radar (https://dash.cloudflare.com/sign-up). Profile > API Tokens
Sign Up

```bash 
uv run data_collection.py --api_token "API_TOKEN"
```
Preprocess
```bash 
uv run preprocess.py
uv run xgbranker_features_gene.py
```
Model building
```bash
uv run lstm.py
uv run liner_regression.py
uv run xgbranker_simple.py
uv run xgbranker.py
```
Test & Evaluation
```bash
uv run test.py
uv run computational_time.py
```

Thank you very much for Clouldflare Radar Team.

## Memo
Cloudflare API should be 5.0.0b1 or later.
Python 3.12
https://pypi.org/project/cloudflare/

