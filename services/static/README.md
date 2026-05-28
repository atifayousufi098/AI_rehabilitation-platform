Place static assets for the backend here.

- Videos: put 3D demonstration MP4s under `services/static/videos/`.
  Example path: `services/static/videos/demo_exercise.mp4`

The app mounts the `services/static` folder at the `/static` URL.
You can reference a demo video at `/static/videos/demo_exercise.mp4` from the frontend.

Notes:
- For interactive 3D demos, consider adding a small Three.js scene in `index.html` that loads a GLTF model.
- Large video files should be stored separately (S3 or CDN) for production.
