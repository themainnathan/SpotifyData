"""Load and clean my Spotify export, summarize my daily listening, and evaluate classifiers."""

# Programmer: Nathan Main
# Class: CPSC 222, Fall 2026
# Assignment: Quantified Self project demo
# Date: December 3, 2026

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

MILLISECONDS_PER_MINUTE = 60_000
PACIFIC_TIME = "America/Los_Angeles"
SPOTIFY_TIME_FORMAT = "%Y-%m-%d %H:%M"
MINUTES_PER_DAY = 1_440
DAYS_PER_WEEK = 7
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
WEEKDAY_COLOR = "#305e77"
WEEKEND_COLOR = "#16825d"
REPEAT_BINS = (-1, 0, 4, 19, float("inf"))
REPEAT_LABELS = ("0", "1–4", "5–19", "20+")
TARGET = "outside_playlist"
GROUP = "song_group"
FEATURES = (
    "minutes_played",
    "log_earlier_song_plays",
    "log_earlier_artist_plays",
    "time_sin",
    "time_cos",
    "is_weekend",
)
CLASS_LABELS = ("In playlists", "Outside playlists")
KNN_NEIGHBORS = (5, 15, 31, 61)
TREE_DEPTHS = (2, 4, 6, 9)
TREE_LEAF_SIZES = (25, 75, 150)
F_BETA = 0.5

def load_listening_history(history_files):
    """Combine the Spotify history files into one DataFrame.

    Parameter history_files: filenames for the music history JSON files
    Returns: the combined raw history and the row count from each file
    """
    history_parts = []
    file_counts = {}
    for filename in history_files:
        with open(filename, encoding="utf-8-sig") as history_file:
            part = pd.DataFrame(json.load(history_file))
        history_parts.append(part)
        file_counts[filename] = len(part)

    return pd.concat(history_parts, ignore_index=True), file_counts


def song_keys(songs):
    """Build matching artist and track keys from a DataFrame of songs.

    Parameter songs: DataFrame with artist and track columns
    Returns: a MultiIndex of normalized artist and track pairs
    """
    artists = songs["artist"].str.strip().str.normalize("NFC").str.casefold()
    tracks = songs["track"].str.strip().str.normalize("NFC").str.casefold()
    return pd.MultiIndex.from_arrays([artists, tracks])


def load_playlist_songs(playlist_filename):
    """Collect the distinct song keys from my exported playlists.

    Parameter playlist_filename: filename of the playlist JSON export
    Returns: an index of unique artist and track pairs and playlist row counts
    """
    with open(playlist_filename, encoding="utf-8-sig") as playlist_file:
        playlists = json.load(playlist_file)["playlists"]

    playlist_songs = []
    item_count = 0
    for playlist in playlists:
        for item in playlist["items"]:
            item_count += 1
            track = item.get("track")
            if track and track.get("artistName") and track.get("trackName"):
                playlist_songs.append((track["artistName"], track["trackName"]))

    songs = pd.DataFrame(playlist_songs, columns=["artist", "track"], dtype="string")
    song_index = song_keys(songs).unique()
    counts = {
        "Playlists": len(playlists),
        "Playlist item rows": item_count,
        "Playlist rows with a song": len(songs),
        "Distinct playlist songs": len(song_index),
    }
    return song_index, counts


def clean_listening_history(raw_history, playlist_songs):
    """Clean playback records and flag tracks found in my playlist export.

    Parameter raw_history: DataFrame of Spotify music history records
    Parameter playlist_songs: normalized artist and track keys from my playlists
    Returns: a cleaned DataFrame and counts for each cleaning step
    """
    # Spotify reports playback end times in UTC.
    listening = pd.DataFrame({
        "ended_at_utc": pd.to_datetime(
            raw_history["endTime"], format=SPOTIFY_TIME_FORMAT,
            errors="coerce", utc=True,
        ),
        "artist": raw_history["artistName"].astype("string").str.strip(),
        "track": raw_history["trackName"].astype("string").str.strip(),
        "milliseconds_played": pd.to_numeric(raw_history["msPlayed"], errors="coerce"),
    })

    duration = listening["milliseconds_played"]
    valid_rows = (
        listening["ended_at_utc"].notna()
        & listening["artist"].fillna("").ne("")
        & listening["track"].fillna("").ne("")
        & duration.ge(0)
        & duration.lt(float("inf"))
        & duration.eq(duration.round())
    )
    invalid_count = int((~valid_rows).sum())
    listening = listening.loc[valid_rows].copy()

    # I count a play only when Spotify logged some listening time.
    zero_duration = listening["milliseconds_played"].eq(0)
    zero_count = int(zero_duration.sum())
    listening = listening.loc[~zero_duration].copy()
    duplicate_count = int(listening.duplicated().sum())
    listening = listening.drop_duplicates().sort_values("ended_at_utc")
    listening["milliseconds_played"] = listening["milliseconds_played"].astype(int)

    local_time = listening["ended_at_utc"].dt.tz_convert(PACIFIC_TIME)
    listening.insert(1, "listen_date", local_time.dt.tz_localize(None).dt.normalize())
    # A match to the unique playlist lookup adds one flag per play.
    listening["in_exported_playlist"] = song_keys(listening).isin(playlist_songs)

    cleaning_counts = {
        "Raw rows": len(raw_history),
        "Invalid rows removed": invalid_count,
        "Zero-duration rows removed": zero_count,
        "Exact duplicate rows removed": duplicate_count,
        "Playable rows kept": len(listening),
    }
    return listening.reset_index(drop=True), cleaning_counts


def daily_listening_minutes(listening):
    """Total listening minutes for every date in complete Monday-Sunday weeks.

    Parameter listening: cleaned playback records with Pacific dates
    Returns: a Series of minutes indexed by date, including days with zero minutes
    """
    daily_milliseconds = listening.groupby("listen_date")["milliseconds_played"].sum()
    start_date = daily_milliseconds.index.min()
    end_date = daily_milliseconds.index.max()
    all_dates = pd.date_range(start_date, end_date)
    daily_milliseconds = daily_milliseconds.reindex(all_dates, fill_value=0)
    daily_minutes = daily_milliseconds / MILLISECONDS_PER_MINUTE

    # The first and last dates can be partial days in the export.
    daily_minutes = daily_minutes.iloc[1:-1]
    week_starts = daily_minutes.index.to_period("W-SUN").start_time
    days_in_week = daily_minutes.groupby(week_starts).transform("size")
    return daily_minutes.loc[days_in_week.eq(DAYS_PER_WEEK)]


def weekly_listening_averages(daily_minutes):
    """Pair each week's weekday and weekend averages in minutes per day.

    Parameter daily_minutes: Series of daily listening totals for complete weeks
    Returns: a DataFrame with weekday and weekend means for each week
    """
    week_starts = daily_minutes.index.to_period("W-SUN").start_time
    is_weekend = daily_minutes.index.dayofweek >= 5
    weekday_minutes = daily_minutes.loc[~is_weekend]
    weekend_minutes = daily_minutes.loc[is_weekend]
    weekday_means = weekday_minutes.groupby(week_starts[~is_weekend]).mean()
    weekend_means = weekend_minutes.groupby(week_starts[is_weekend]).mean()
    return pd.DataFrame({"weekday": weekday_means, "weekend": weekend_means})

def summarize_playlist_matches(listening):
    """Compare playlist membership by playback and by unique song.

    Parameter listening: cleaned play rows with a playlist match flag
    Returns: a count and percentage table for both units of analysis
    """
    distinct_songs = listening.loc[~song_keys(listening).duplicated()]
    counts = pd.DataFrame(
        {
            "In playlists": [
                listening["in_exported_playlist"].sum(),
                distinct_songs["in_exported_playlist"].sum(),
            ],
            "Total": [len(listening), len(distinct_songs)],
        },
        index=["All plays", "Distinct songs"],
    )
    counts["Outside playlists"] = counts["Total"] - counts["In playlists"]
    counts["Percent in playlists"] = 100 * counts["In playlists"] / counts["Total"]
    return counts

def plot_day_averages(daily_minutes):
    """Plot mean minutes by day of week.

    Parameter daily_minutes: daily totals indexed by local date
    """
    averages = daily_minutes.groupby(daily_minutes.index.dayofweek).mean()
    _, axis = plt.subplots(figsize=(8.4, 3.5), layout="constrained")
    colors = [WEEKDAY_COLOR] * 5 + [WEEKEND_COLOR] * 2
    bars = axis.bar(WEEKDAYS, averages, color=colors)
    axis.bar_label(bars, fmt="%.0f", padding=3)
    axis.set_ylim(0, averages.max() * 1.16)
    axis.set(
        title="My average Spotify listening by day of week",
        xlabel="Day of week",
        ylabel="Minutes per day",
    )
    plt.show()

def plot_playlist_matches(match_counts):
    """Plot the share of plays and distinct songs found in my playlist export.

    Parameter match_counts: table from summarize_playlist_matches
    """
    _, axis = plt.subplots(figsize=(8.4, 2.6), layout="constrained")
    bars = axis.barh(
        match_counts.index,
        match_counts["Percent in playlists"],
        color=[WEEKEND_COLOR, WEEKDAY_COLOR],
    )
    axis.bar_label(bars, fmt="%.1f%%", padding=5)
    axis.invert_yaxis()
    axis.set(
        xlim=(0, 100),
        title="Overlap between my listening and my exported playlists",
        xlabel="Percent matched",
    )
    plt.show()

def paired_weekend_test(weekly_averages, alpha):
    """Test the mean of within-week weekend minus weekday differences.

    Parameter weekly_averages: paired weekday and weekend means by week
    Parameter alpha: significance level for the two-sided test and interval
    Returns: a Series of test statistics and the confidence interval limits
    """
    differences = weekly_averages["weekend"] - weekly_averages["weekday"]
    # t test
    result = stats.ttest_rel(weekly_averages["weekend"], weekly_averages["weekday"])
    interval = result.confidence_interval(confidence_level=1 - alpha)
    return pd.Series({
        "Paired weeks": len(differences),
        "Mean minutes per weekday": weekly_averages["weekday"].mean(),
        "Mean minutes per weekend day": weekly_averages["weekend"].mean(),
        "Mean weekend minus weekday": differences.mean(),
        "Standard deviation of differences": differences.std(ddof=1),
        "Standard error of the mean difference": stats.sem(differences),
        "Degrees of freedom": result.df,
        "t statistic": result.statistic,
        "Two-sided p-value": result.pvalue,
        "Confidence interval, lower": interval.low,
        "Confidence interval, upper": interval.high,
    })

def earlier_play_counts(end_times, group_keys):
    """Count playback records that ended before each play's logged minute.

    Parameter end_times: Series of UTC playback end times
    Parameter group_keys: one song or artist group key per play, in row order
    Returns: an array of counts aligned to the playback rows
    """
    play_minutes = pd.DataFrame({"group": group_keys, "minute": end_times})
    plays_by_minute = play_minutes.groupby(["group", "minute"], sort=True).size()

    # Spotify timestamps have minute resolution. Tied plays share a prior count.
    earlier_counts = plays_by_minute.groupby(level="group").cumsum() - plays_by_minute
    return earlier_counts.reindex(pd.MultiIndex.from_frame(play_minutes)).to_numpy()

def make_classification_data(listening):
    """Build behavior predictors, group identifiers and labels for each play.

    Parameter listening: cleaned playback data with playlist membership
    Returns: one modeling row per play, including earlier play counts
    """
    keys = song_keys(listening)
    song_groups, _ = keys.factorize()
    end_times = listening["ended_at_utc"]
    local_time = end_times.dt.tz_convert(PACIFIC_TIME)
    minute_of_day = local_time.dt.hour * 60 + local_time.dt.minute
    time_angle = 2 * np.pi * minute_of_day / MINUTES_PER_DAY

    earlier_song = earlier_play_counts(end_times, song_groups)
    earlier_artist = earlier_play_counts(end_times, keys.get_level_values(0))
    return pd.DataFrame({
        GROUP: song_groups,
        TARGET: (~listening["in_exported_playlist"]).astype(int),
        "earlier_song_plays": earlier_song,
        "minutes_played": listening["milliseconds_played"] / MILLISECONDS_PER_MINUTE,
        "log_earlier_song_plays": np.log1p(earlier_song),
        "log_earlier_artist_plays": np.log1p(earlier_artist),
        "time_sin": np.sin(time_angle),
        "time_cos": np.cos(time_angle),
        "is_weekend": (local_time.dt.dayofweek >= 5).astype(int),
    })

def summarize_repeats(model_data):
    """Summarize playlist status at different points in a song's play history.

    Parameter model_data: play-level features and outside-playlist labels
    Returns: a table of counts and percentages by number of earlier plays
    """
    repeat_group = pd.cut(
        model_data["earlier_song_plays"], bins=REPEAT_BINS, labels=REPEAT_LABELS
    )
    summary = model_data.groupby(repeat_group, observed=True)[TARGET].agg(
        plays="size", outside_plays="sum"
    )
    summary["percent_outside"] = 100 * summary["outside_plays"] / summary["plays"]
    return summary

def plot_repeats(repeat_summary):
    """Plot the share of outside plays in each previous-listen group.

    Parameter repeat_summary: table from summarize_repeats
    """
    _, axis = plt.subplots(figsize=(8.4, 3.3), layout="constrained")
    bars = axis.bar(
        repeat_summary.index, repeat_summary["percent_outside"], color=WEEKEND_COLOR
    )
    axis.bar_label(bars, fmt="%.1f%%", padding=4)
    axis.set(
        ylim=(0, 100),
        title="Plays outside my playlists by how often I had heard the song",
        xlabel="Earlier plays of the same song in this export",
        ylabel="Plays outside playlists (%)",
    )
    plt.show()

def split_by_song(model_data, random_seed):
    """Take one stratified group fold as a holdout containing whole songs.

    Parameter model_data: DataFrame of play rows and song group identifiers
    Parameter random_seed: seed used to reproduce the split
    Returns: training and test DataFrames with disjoint songs
    """
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_seed)
    train_rows, test_rows = next(
        splitter.split(model_data, model_data[TARGET], groups=model_data[GROUP])
    )
    return model_data.iloc[train_rows], model_data.iloc[test_rows]

def summarize_split(training, test):
    """Show both event and song counts for the two partitions.

    Parameter training: play rows used for fitting and model selection
    Parameter test: separate play rows used for final scoring
    Returns: a table with partition sizes and positive class percentages
    """
    partitions = []
    for rows in (training, test):
        songs = rows.drop_duplicates(GROUP)
        partitions.append({
            "Plays": len(rows),
            "Distinct songs": len(songs),
            "Outside plays": rows[TARGET].sum(),
            "Outside plays (%)": 100 * rows[TARGET].mean(),
            "Outside songs (%)": 100 * songs[TARGET].mean(),
        })
    return pd.DataFrame(partitions, index=["Training", "Held-out test"])

def select_models(training, random_seed):
    """Tune kNN and a decision tree with training-only grouped validation.

    Parameter training: modeling rows from the training songs
    Parameter random_seed: seed for the validation folds and the decision tree
    Returns: a dictionary of fitted grid searches, keyed by classifier
    """
    # I learn the kNN scaler within each validation fold.
    # https://scikit-learn.org/stable/modules/compose.html#pipeline
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier())
    tree = DecisionTreeClassifier(random_state=random_seed)
    candidates = {
        "kNN": (knn, {"kneighborsclassifier__n_neighbors": KNN_NEIGHBORS}),
        "Decision tree": (tree, {
            "max_depth": TREE_DEPTHS, "min_samples_leaf": TREE_LEAF_SIZES
        }),
    }
    folds = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=random_seed)
    scorer = make_scorer(fbeta_score, beta=F_BETA, zero_division=0)

    searches = {}
    for name, (estimator, grid) in candidates.items():
        search = GridSearchCV(
            estimator, grid, scoring=scorer, cv=folds, error_score="raise"
        )
        search.fit(training[list(FEATURES)], training[TARGET], groups=training[GROUP])
        searches[name] = search
    return searches

def compare_models(searches, training, test):
    """Score the classifiers and two reference predictions on the same plays.

    Parameter searches: fitted kNN and tree searches
    Parameter training: play rows used to fit the dummy classifier
    Parameter test: play rows for final scoring
    Returns: a performance table and a dictionary of test predictions
    """
    training_features = training[list(FEATURES)]
    test_features = test[list(FEATURES)]
    truth = test[TARGET]
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(training_features, training[TARGET])
    predictions = {
        "Majority class": dummy.predict(test_features),
        "No earlier plays": test["earlier_song_plays"].eq(0).astype(int),
    }
    for name, search in searches.items():
        predictions[name] = search.predict(test_features)

    scores = []
    for predicted in predictions.values():
        scores.append({
            "Accuracy": accuracy_score(truth, predicted),
            "Precision": precision_score(truth, predicted, zero_division=0),
            "Recall": recall_score(truth, predicted, zero_division=0),
            "F0.5": fbeta_score(truth, predicted, beta=F_BETA, zero_division=0),
            "Plays flagged": int(predicted.sum()),
        })
    return pd.DataFrame(scores, index=predictions.keys()), predictions

def plot_confusion_matrices(truth, predictions):
    """Show count-based confusion matrices for the two trained classifiers.

    Parameter truth: true outside-playlist labels for held-out plays
    Parameter predictions: mapping of model names to predicted labels
    """
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for axis, (name, labels) in zip(axes, predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            truth, labels, labels=[0, 1], display_labels=CLASS_LABELS,
            values_format="d", colorbar=False, cmap="Blues", ax=axis,
        )
        axis.set_title(name)
        axis.set(xlabel="Predicted class", ylabel="Actual class")
    figure.suptitle("Playlist membership on held-out songs")
    plt.show()