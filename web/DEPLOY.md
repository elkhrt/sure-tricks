# Deploying Sure Tricks (Web & Mobile PWA)

Sure Tricks is a **100% static web application** (React + TypeScript + Rust WebAssembly). There is **no backend server**: all exact single-dummy and sure-tricks solving runs locally in the user's browser, and optional AI coaching uses Bring-Your-Own-AI (BYOAI) keys stored in `localStorage`.

On iOS Safari and Android Chrome, users can tap **Share → Add to Home Screen** (or **Install App**) to run it as an offline-capable full-screen mobile app.

---

## 1. Build the Static Production Bundle

If you edited Rust engine code in `crates/`:

```bash
export PATH="$HOME/.cargo/bin:$PATH"
wasm-pack build crates/wasm --target web --out-dir ../../web/pkg --release
```

Build the production web bundle into `web/dist/`:

```bash
cd web
npm install
npm run build
```

Test the production build locally on desktop or phone (same Wi-Fi):

```bash
cd web
npm run preview -- --host
```

---

## 2. Publish `web/dist/` (Pick Any Free Static Host)

### Option A: Cloudflare Pages (Recommended — fast global edge + instant preview URLs)
```bash
npx wrangler pages deploy web/dist --project-name sure-tricks
```
Or connect your Git repository in the Cloudflare Pages dashboard:
- **Root directory:** `web`
- **Build command:** `npm run build`
- **Build output directory:** `dist`

### Option B: Netlify
```bash
npx netlify-cli deploy --prod --dir=web/dist
```
Or drag-and-drop the `web/dist` folder onto [app.netlify.com/drop](https://app.netlify.com/drop).

### Option C: Vercel
```bash
npx vercel --prod web/dist
```

### Option D: GitHub Pages
Upload `web/dist/` using `actions/deploy-pages` (note: if hosting under a subpath like `/sure-tricks/`, set `base: '/sure-tricks/'` in `web/vite.config.ts` and update `manifest.webmanifest` / `sw.js` paths accordingly).

---

## 3. How Bring-Your-Own-AI (BYOAI) Works

- **No AI needed for core analysis:** The Rust/WASM solver computes exact sure tricks, single-dummy probabilities, and Pareto-optimal lines offline with zero API calls, and all 12 curated championship deals ship with pre-generated natural-language summaries.
- **Optional live coaching for mid-hand & custom deals:** Click **AI Settings** (or **AI Explain**) and choose a provider:
  - **Google Gemini** (`gemini-2.5-flash` / `gemini-2.5-pro`) — free tier available; key also powers **Scan Deal**.
  - **OpenAI** (`gpt-4.1-mini`, `gpt-4o-mini`, `gpt-4.1`).
  - **Anthropic Claude** (`claude-sonnet-4-20250514`, `claude-3-5-haiku-latest`) — direct browser CORS enabled.
  - **Custom OpenAI-Compatible** — OpenRouter, Groq, Together, or local Ollama (`http://localhost:11434/v1`).
- **Privacy:** Keys are saved only in the user's browser `localStorage` and sent directly from the browser to the selected provider. Responses are cached in memory per position so undoing or revisiting never re-bills tokens.
