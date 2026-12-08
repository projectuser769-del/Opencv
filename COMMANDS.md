# Command Reference

## Environment Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Data Collection

```powershell
python src/main.py collect
```

## Model Training

```powershell
python src/main.py train
```

## Live Recognition

```powershell
python src/main.py run
```

## Git Commands

```powershell
git init
git add .
git commit -m "Initial project structure"
git branch -M main
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```
