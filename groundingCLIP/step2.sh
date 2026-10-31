source /opt/conda/etc/profile.d/conda.sh
conda activate mmdet

pip install "numpy==1.24.4" --force-reinstall
pip install "opencv-python==4.8.1.78" --no-deps
pip install pycocotools terminaltables shapely "scipy>=1.10,<2.0"
pip install "transformers==4.40.0"

pip install nltk ftfy regex
pip install lvis --no-deps

python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger'); nltk.download('averaged_perceptron_tagger_eng')"
pip install -e . --no-deps --no-build-isolation
