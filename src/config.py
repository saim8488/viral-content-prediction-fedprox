"""Project paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
MOD = OUT / "models"
REP = OUT / "reports"
DASH = OUT / "dashboard"
for d in (OUT, FIG, MOD, REP, DASH):
    d.mkdir(parents=True, exist_ok=True)

COUNTRIES = ["US", "GB", "CA"]
PRIMARY = "US"

# Reproducibility
SEED = 42

# Viral target: per-category top-percentile by max views
VIRAL_PERCENTILE = 90  # top 10% within category becomes viral=1

# Train/test sizes
TEST_SIZE = 0.20
CV_FOLDS = 5

# NLP feature caps (kept small to control sparsity + fit memory)
TFIDF_TITLE_MAX = 200
TFIDF_TAGS_MAX = 100
TFIDF_DESC_MAX = 100
