# Replacing the placeholder videos

This Space ships with synthetic placeholder clips (moving gray rectangles,
generated at build time by `generate_placeholder_videos.py`) so the app runs
without any external video dependency. They're useful for confirming the
pipeline, scheduler, and dashboard all wire together correctly, but YOLO
won't find real vehicles in them (they're not real footage).

## To use real traffic footage

1. Get 4 short video clips (a few seconds to a couple minutes each; keep them
   small — free Spaces have limited storage and slow CPU decode). Free
   sources: pexels.com/videos, pixabay.com/videos (search "traffic
   intersection"), or your own dashcam/phone footage of a real junction.
2. On your Space's page on huggingface.co, go to **Files** → **Add file** →
   **Upload files**, and upload them as `videos/north.mp4`, `videos/south.mp4`,
   `videos/east.mp4`, `videos/west.mp4` (overwriting the placeholders).
3. The Space will automatically rebuild and restart with the new files.

Keep each clip under ~20MB if possible — free-tier Spaces have a relatively
small total repo size limit, and large files slow down every rebuild.
