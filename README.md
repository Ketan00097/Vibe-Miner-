# Vibe Miner

A data mining project that groups songs by "taste" and predicts their mood from audio features. Built with Python, pandas, scikit-learn and Matplotlib.

## What it does

1. **Cleans the data.** Fills missing `valence` values and treats `tempo = 400` (a placeholder, not a real BPM) as missing. Gaps are filled with the median of the song's genre.
2. **Clusters songs by taste.** Standardises the audio features and runs KMeans with 4 clusters. A PCA plot shows the clusters in 2D.
3. **Flags outliers.** Isolation Forest marks unusual songs (about 1.7%), shown as red crosses on the plot.
4. **Predicts mood.** A Random Forest classifier predicts one of four moods: `chill`, `energetic`, `happy` or `sad`.

## Dataset

`songs.csv` has 3,040 songs and these columns:

| Column | Meaning |
|---|---|
| `song_id` | Unique song ID |
| `danceability`, `energy`, `valence`, `acousticness` | Audio scores from 0 to 1 |
| `tempo` | Beats per minute |
| `loudness` | Loudness in dB |
| `genre` | edm, rock, pop, lofi, jazz or hiphop |

Known issues handled by the script: 62 missing `valence` values and 15 `tempo` values capped at 400.

## How mood is defined

The dataset has no mood column, so mood is derived from the valence/energy plane:

| | Energy < 0.5 | 0.5 to 0.6 | Energy >= 0.6 |
|---|---|---|---|
| **Valence >= 0.5** | happy | happy | energetic |
| **Valence < 0.5** | chill | sad | sad |

Because the label comes from `valence` and `energy`, and the classifier can see those columns, its accuracy is very high (about 99.9%). Treat this as a demonstration of the pipeline, not as proof the model understands music. To make it a harder test, remove `valence` and `energy` from the classifier's inputs.

## Run it

Requires Python 3.9 or newer.

```bash
python -m pip install pandas scikit-learn matplotlib
python vibe_miner.py
```

Keep `songs.csv` in the same folder as `vibe_miner.py`. The script prints cleaning stats, cluster profiles and a classification report, then saves two images.

## Output

- `clusters.png`: song taste clusters (PCA view) with outliers marked.
- `confusion_matrix.png`: mood prediction results on a held-out 25% test set.

## Results from the included run

- KMeans (k = 4) silhouette score: about 0.12, so the clusters overlap and are only loosely separated.
- 52 outliers flagged.
- Mood prediction accuracy on 747 test songs: about 99.9%, for the reason given above.

## Project files

```
vibe_miner.py          main script
songs.csv              dataset
clusters.png           cluster plot
confusion_matrix.png   mood prediction plot
```

## Tech

Python, pandas, NumPy, scikit-learn (KMeans, PCA, IsolationForest, RandomForest), Matplotlib.
