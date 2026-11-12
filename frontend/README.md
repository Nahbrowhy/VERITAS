# Frontend

The Next.js dashboard checks backend/model status, validates image uploads, sends images to FastAPI, and displays actual predictions and Grad-CAM explanations. It contains no mock predictions.

From this directory:

```powershell
npm install
Copy-Item .env.example .env.local
npm run dev
```

By default the UI connects to `http://127.0.0.1:8000`. Set `NEXT_PUBLIC_API_BASE_URL` in `.env.local` to override it. Start the backend separately; see `../backend/README.md`.
