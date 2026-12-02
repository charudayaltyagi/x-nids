# Dataset placement

The CIC-IDS2017 `MachineLearningCVE` archive has been extracted into this
directory as eight CSV files. You can also use UNSW-NB15 by placing its CSV
files here. All CSV files used in one run must have the same columns and a
recognized attack-label column (`Label`, `attack_cat`, or `attack`). You can
also pass an explicit target column to the preprocessing functions.

Train the model from the project root with `python -m src.train`. This uses a
bounded 50,000-row stratified sample by default and reserves up to 250 rows
per attack class before sampling the common classes. This keeps CIC-IDS2017's
rare attacks in the training data. Use `--min-rows-per-class` to change that
reserve. `python -m src.train --max-rows 0` uses the full dataset and needs
substantially more memory. The dataset files are local inputs and should not
be committed to source control.
