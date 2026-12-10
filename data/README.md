# Data folder

Put the **Quora Question Pairs** CSV here as `data/Data.csv` (not included in the repository).

Expected columns: `id, qid1, qid2, question1, question2, is_duplicate`

Download: [Quora Question Pairs on Kaggle](https://www.kaggle.com/competitions/quora-question-pairs) (`train.csv`, rename it to `Data.csv`).
Only the pairs with `is_duplicate == 1` are used as paraphrase pairs.
