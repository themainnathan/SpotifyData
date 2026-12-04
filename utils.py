"""Load and clean my Spotify export and summarize my daily listening."""

# Programmer: Nathan Main
# Class: CPSC 222, Fall 2026
# Assignment: Quantified Self project demo
# Date: December 3, 2026

import json

import pandas as pd


MILLISECONDS_PER_MINUTE = 60_000
PACIFIC_TIME = "America/Los_Angeles"
SPOTIFY_TIME_FORMAT = "%Y-%m-%d %H:%M"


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
    Returns: a MultiIndex of unique artist and track pairs
    """
    with open(playlist_filename, encoding="utf-8-sig") as playlist_file:
        playlists = json.load(playlist_file)["playlists"]

    playlist_songs = []
    for playlist in playlists:
        for item in playlist["items"]:
            track = item.get("track")
            if track and track.get("artistName") and track.get("trackName"):
                playlist_songs.append((track["artistName"], track["trackName"]))

    songs = pd.DataFrame(playlist_songs, columns=["artist", "track"], dtype="string")
    return song_keys(songs).unique()


def clean_listening_history(raw_history, playlist_songs):
    """Clean playback records and flag tracks found in my playlist export.

    Parameter raw_history: DataFrame of Spotify music history records
    Parameter playlist_songs: normalized artist and track keys from my playlists
    Returns: a cleaned DataFrame and counts for each cleaning step
    """
    # Spotify reports playback end times in UTC.
    # https://support.spotify.com/us/article/understanding-your-data/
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
    all_dates = pd.date_range(daily_milliseconds.index.min(), daily_milliseconds.index.max())
    daily_minutes = daily_milliseconds.reindex(all_dates, fill_value=0) / MILLISECONDS_PER_MINUTE

    # The first and last dates can be partial days in the export.
    daily_minutes = daily_minutes.iloc[1:-1]
    week_starts = daily_minutes.index.to_period("W-SUN").start_time
    days_in_week = daily_minutes.groupby(week_starts).transform("size")
    return daily_minutes.loc[days_in_week.eq(7)]


def weekly_listening_averages(daily_minutes):
    """Pair each week's weekday and weekend averages in minutes per day.

    Parameter daily_minutes: Series of daily listening totals for complete weeks
    Returns: a DataFrame with weekday and weekend means for each week
    """
    week_starts = daily_minutes.index.to_period("W-SUN").start_time
    is_weekend = daily_minutes.index.dayofweek >= 5
    weekday_means = daily_minutes.loc[~is_weekend].groupby(week_starts[~is_weekend]).mean()
    weekend_means = daily_minutes.loc[is_weekend].groupby(week_starts[is_weekend]).mean()
    return pd.DataFrame({"weekday": weekday_means, "weekend": weekend_means})
