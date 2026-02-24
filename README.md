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
```
Model building
```bash 
uv run xgbranker_features_gene.py
uv run 
```
Test
```bash 
uv run lstem.py
```
Evaluation
```bash 
```

Acknowlogement
Thank you very much for Clouldflare Radar Team.

## Memo
Cloudflare API should be 5.0.0b1 or later.

Python 3.12

https://pypi.org/project/cloudflare/

