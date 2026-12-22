Make short and long format clip for GTA 6 youtube videos.

Short Videos - 30 to 1:20 seconds YT shorts
Long Video - 5 to 10 minutes of YT videos

Assets directory have config for channel intro after the hook with the audio effects.

Output directory will save the short & long videos with video title, video tags and video description.

Profiles hold the task that the AI will perform.

Command to Run the mode - 

python3 -m json.tool assets/cta_theme.json >/dev/null && ./clip "https://www.youtube.com/your_video_link" --private or --public

add --private = if video is private
add --public = if video is public

Note - Import your Own Gemini Key to run the model.
