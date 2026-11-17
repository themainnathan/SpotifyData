import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
import pandas as pd

# 1. Authenticate using your app credentials
client_id = '5947bd396f3a4f0c8c2633d06a1e366f'
client_secret = '126875ff368a46379270c04a5361dcf5'
auth_manager = SpotifyClientCredentials(client_id=client_id, client_secret=client_secret)
sp = spotipy.Spotify(auth_manager=auth_manager)

# 2. Fetch tracks from a public playlist (replace with your playlist ID)
playlist_id = '37i9dQZF1DXcBWIGoYBM5M'
results = sp.playlist_tracks(playlist_id)

# 3. Extract the fields you want
tracks_data = []
for item in results['items']:
    track = item['track']
    if track:
        tracks_data.append({
            'Track Name': track['name'],
            'Artist': ', '.join([artist['name'] for artist in track['artists']]),
            'Album': track['album']['name'],
            'Release Date': track['album']['release_date'],
            'Popularity': track['popularity'],
            'Duration (ms)': track['duration_ms'],
            'Spotify URL': track['external_urls']['spotify']
        })

# 4. Convert to a DataFrame and export to CSV
df = pd.DataFrame(tracks_data)
df.to_csv('spotify_data.csv', index=False, encoding='utf-8')
print("Exported successfully to spotify_data.csv")
