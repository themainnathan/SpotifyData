# SpotifyData
### Quantified Self | My Spotify Listening

#### Nathan Main | CPSC 222 | Fall 2026 | DA8/Quantified Self Project

I use a year of my Spotify data to compare weekday and weekend listening. I also test whether the details of a play and my prior listening can identify songs outside my exported playlists. I compare k-nearest neighbors and a decision tree on the same held-out songs. I don't prioritize accuracy because my uneven class distribution would give a dummy variable accuracy by choosing the more weighted class. I prioritize precision because I want the flagged plays to make a useful review list that are short and mostly actually outside my playlists.

| File | Purpose |
| --- | --- |
| NathanSpotify.ipynb | My technical report, code, plots, and model results |
| utils.py | Data loading, cleaning, analysis, plotting, and classifier utilities |
| StreamingHistory_music_0.json, StreamingHistory_music_1.json, StreamingHistory_music_2.json | Original Spotify music playback history |
| Playlist1.json | Original Spotify playlist snapshot used to create the class label |
| spotify_listening_cleaned.csv | Regenerated play-level table with the playlist match flag |
| spotify_classifier_results.csv | Regenerated held-out metrics for both classifiers and both baselines |

##### Run the notebook
I use Python with JupyterLab, pandas, NumPy, Matplotlib, SciPy, scikit-learn, and time-zone data.
I put the notebook, utility module, and four input JSON files in the same folder. I open the notebook, select the Python kernel for my environment and run all cells.

##### Data Notes
I match normalized artist and track names because the music history export lacks Spotify track IDs. Repeat plays remain separate, and all plays of each song stay together when I split the classifier data. The positive class, 1, means the song is absent from the exported playlist snapshot. The label describes the snapshot and does not indicate whether a song was in a playlist at the time I heard it. The original exports contain personal listening and playlist data.