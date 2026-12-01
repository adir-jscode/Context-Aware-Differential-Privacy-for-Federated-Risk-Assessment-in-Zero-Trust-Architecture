from pathlib import Path
import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def save_notebook(name: str, cells: list) -> None:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }
    notebook["cells"] = cells
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK_DIR / name)


def main() -> None:
    save_notebook(
        "01_data_understanding_EDA.ipynb",
        [
            nbf.v4.new_markdown_cell(
                "# 01 - UNSW-NB15 Data Understanding and EDA\n\n"
                "Network attack detection predicts `label`. This notebook keeps `id` and "
                "`attack_cat` out of model inputs and documents data quality, distributions, "
                "duplicate records, correlations, heavy tails, and leakage decisions."
            ),
            nbf.v4.new_code_cell(
                "from pathlib import Path\n"
                "import sys\n"
                "ROOT = Path.cwd().resolve()\n"
                "if not (ROOT / 'src').exists():\n"
                "    ROOT = ROOT.parent\n"
                "sys.path.insert(0, str(ROOT))\n"
                "\n"
                "from src.data.eda import load_unsw, run_eda\n"
                "combined = load_unsw(ROOT / 'data/raw/unsw_train.csv', ROOT / 'data/raw/unsw_test.csv')\n"
                "report = run_eda(combined, ROOT / 'experiments/eda')\n"
                "report"
            ),
            nbf.v4.new_code_cell(
                "import pandas as pd\n"
                "import matplotlib.pyplot as plt\n"
                "\n"
                "print(combined.shape)\n"
                "display(combined.head())\n"
                "display(combined['label'].value_counts().rename(index={0: 'normal', 1: 'malicious'}))\n"
                "display(combined['attack_cat'].value_counts())"
            ),
            nbf.v4.new_code_cell(
                "import seaborn as sns\n"
                "\n"
                "numeric = [c for c in combined.columns if c not in {'id','label','attack_cat','partition_origin'} "
                "and pd.api.types.is_numeric_dtype(combined[c])]\n"
                "correlations = combined[numeric].corrwith(combined['label']).sort_values(key=abs, ascending=False)\n"
                "display(correlations.head(20).to_frame('correlation_with_label'))\n"
                "\n"
                "fig, ax = plt.subplots(figsize=(8, 10))\n"
                "correlations.head(20).plot.barh(ax=ax)\n"
                "ax.invert_yaxis()\n"
                "ax.set_title('Top numeric correlations with UNSW-NB15 label')\n"
                "plt.tight_layout()\n"
                "plt.show()"
            ),
            nbf.v4.new_markdown_cell(
                "## Explicit decisions\n\n"
                "- `label` is the binary target.\n"
                "- `id` and `attack_cat` are excluded from binary model features.\n"
                "- No missing or infinite values were found.\n"
                "- Exact repeated feature vectors exist and are investigated rather than automatically dropped.\n"
                "- Mixed-label repeated feature-vector groups are excluded because they are ambiguous.\n"
                "- Synthetic ZTA context must not be derived from `label` or `attack_cat`; it is a separate stage."
            ),
        ],
    )

    save_notebook(
        "02_preprocessing_feature_engineering.ipynb",
        [
            nbf.v4.new_markdown_cell(
                "# 02 - Leakage-Aware Preprocessing and Feature Engineering\n\n"
                "This notebook fits preprocessing on training data only. Exact feature-vector groups "
                "are kept within one partition, and 70/15/15 train/validation/test ratios are "
                "implemented with a group-aware split."
            ),
            nbf.v4.new_code_cell(
                "from pathlib import Path\n"
                "import sys\n"
                "ROOT = Path.cwd().resolve()\n"
                "if not (ROOT / 'src').exists():\n"
                "    ROOT = ROOT.parent\n"
                "sys.path.insert(0, str(ROOT))\n"
                "\n"
                "from src.data.eda import load_unsw\n"
                "from src.data.preprocessing import run_preprocessing\n"
                "combined = load_unsw(ROOT / 'data/raw/unsw_train.csv', ROOT / 'data/raw/unsw_test.csv')\n"
                "summary = run_preprocessing(combined, ROOT / 'data/processed', seed=42)\n"
                "summary"
            ),
            nbf.v4.new_code_cell(
                "import pandas as pd\n"
                "import numpy as np\n"
                "import joblib\n"
                "\n"
                "train = pd.read_csv(ROOT / 'data/processed/train.csv')\n"
                "validation = pd.read_csv(ROOT / 'data/processed/validation.csv')\n"
                "test = pd.read_csv(ROOT / 'data/processed/test.csv')\n"
                "arrays = np.load(ROOT / 'data/processed/preprocessed_arrays.npz')\n"
                "\n"
                "print('Train/validation/test:', train.shape, validation.shape, test.shape)\n"
                "print('Transformed train shape:', arrays['X_train'].shape)\n"
                "print('All transformed values finite:', np.isfinite(arrays['X_train']).all())"
            ),
            nbf.v4.new_markdown_cell(
                "## Engineered network features\n\n"
                "- Total packets and bytes\n"
                "- Source/destination packet and byte ratios\n"
                "- Directional bytes per packet\n"
                "- Source/destination byte balance\n"
                "- Measured `log1p` variants for heavy-tailed fields\n\n"
                "Numeric features use median imputation plus `RobustScaler`; categorical features use "
                "most-frequent imputation plus unknown-safe one-hot encoding."
            ),
        ],
    )


if __name__ == "__main__":
    main()

