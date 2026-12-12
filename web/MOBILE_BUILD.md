# Sure Tricks — Mobile Build & Install Guide

Sure Tricks runs on phones in two modes with zero code changes:
1. **Installable Mobile PWA** (ready immediately — offline-capable, WASM Web Worker solver, Android Share Sheet support).
2. **Native ARM64 iOS / Android App via Capacitor** (links `crates/mobile-ffi` directly for native ARM64 Rust speed; `src/nativeBridge.ts` automatically prefers `SureTricksNative` when present and falls back to WASM in browsers/PWAs).

---

## 1. Install Immediately as a Phone App (PWA)

Deploy `web/dist` over HTTPS (e.g., Cloudflare Pages, Vercel, Netlify, or `vite preview` behind a tunnel):

```bash
cd web
npm install
npm run build
```

### iPhone / iPad (Safari)
1. Open the deployed HTTPS URL in **Safari**.
2. Tap the **Share** button (`□↑`) → **Add to Home Screen** → **Add**.
3. Launch **Sure Tricks** from your home screen — it opens full-screen (`standalone`) with offline caching via `/sw.js`.

### Android (Chrome — with Share Sheet Screenshot Scanning)
1. Open the deployed HTTPS URL in **Chrome**.
2. Tap the **Install app** banner (or menu `⋮` → **Install app** / **Add to Home screen**).
3. **Share screenshots straight into the analyzer**: from BBO, Funbridge, Photos, or any screenshot notification, tap **Share → Sure Tricks**. The Service Worker intercepts `POST /share-target`, caches the image, and opens the Scan Deal modal automatically.

---

## 2. Build Native ARM64 iOS (`.ipa`) & Android (`.apk`) Apps via Capacitor

Requires **Xcode** (for iOS) and/or **Android Studio + NDK** (for Android), plus Rust mobile targets.

### Step A: Build the Web Bundle & Initialize Capacitor

```bash
cd web
npm install
npm run build

# Install Capacitor CLI & platform packages
npm install @capacitor/core
npm install -D @capacitor/cli @capacitor/ios @capacitor/android

# Add native projects (uses capacitor.config.ts)
npx cap add ios
npx cap add android
npx cap sync
```

### Step B: Compile Native ARM64 Rust FFI (`crates/mobile-ffi`)

#### iOS (`libsure_tricks_ffi.a` — `aarch64-apple-ios`)
```bash
rustup target add aarch64-apple-ios aarch64-apple-ios-sim

cd ../crates/mobile-ffi
cargo build --release --target aarch64-apple-ios
# Output: target/aarch64-apple-ios/release/libsure_tricks_ffi.a
```

#### Android (`libsure_tricks_ffi.so` — `aarch64-linux-android`)
```bash
rustup target add aarch64-linux-android
cargo install cargo-ndk

cd ../crates/mobile-ffi
cargo ndk -t arm64-v8a -o ../../web/android/app/src/main/jniLibs build --release
# Output: web/android/app/src/main/jniLibs/arm64-v8a/libsure_tricks_ffi.so
```

### Step C: Register the `SureTricksNative` Capacitor Plugin

`src/nativeBridge.ts` checks `window.Capacitor?.Plugins?.SureTricksNative` and calls:

```ts
SureTricksNative.solve({ requestJson: JSON.stringify(req) })
// Expects: { responseJson: string } (or a SolveResponse object)
```

#### iOS (Swift + Bridging Header in Xcode)
1. Open the iOS project:
   ```bash
   cd web && npx cap open ios
   ```
2. Drag `libsure_tricks_ffi.a` into **App → Frameworks, Libraries, and Embedded Content** (Link Binary With Libraries).
3. Expose the C FFI symbols (`sure_tricks_solve_json` / `sure_tricks_free_string`) in your Objective-C Bridging Header, then add a Capacitor plugin `SureTricksNativePlugin.swift`:
   ```swift
   import Capacitor

   @objc(SureTricksNativePlugin)
   public class SureTricksNativePlugin: CAPPlugin, CAPBridgedPlugin {
       public let identifier = "SureTricksNativePlugin"
       public let jsName = "SureTricksNative"
       public let pluginMethods: [CAPPluginMethod] = [
           CAPPluginMethod(name: "solve", returnType: CAPPluginReturnPromise)
       ]

       @objc func solve(_ call: CAPPluginCall) {
           guard let requestJson = call.getString("requestJson") else {
               call.reject("Missing requestJson")
               return
           }
           DispatchQueue.global(qos: .userInitiated).async {
               guard let cResult = sure_tricks_solve_json(requestJson) else {
                   call.reject("Native solver returned null")
                   return
               }
               let responseJson = String(cString: cResult)
               sure_tricks_free_string(cResult)
               call.resolve(["responseJson": responseJson])
           }
       }
   }
   ```
4. Select your Apple Developer Team under **Signing & Capabilities**, then **Product → Archive** to export an `.ipa` (or Run directly on a connected iPhone).

#### Android (Kotlin + JNI in Android Studio)
1. Open the Android project:
   ```bash
   cd web && npx cap open android
   ```
2. Ensure `libsure_tricks_ffi.so` is in `android/app/src/main/jniLibs/arm64-v8a/`.
3. Add a Capacitor plugin `SureTricksNativePlugin.kt` calling the JNI entry point in `libsure_tricks_ffi.so`:
   ```kotlin
   @CapacitorPlugin(name = "SureTricksNative")
   class SureTricksNativePlugin : Plugin() {
       companion object {
           init { System.loadLibrary("sure_tricks_ffi") }
       }

       private external fun solveJson(requestJson: String): String

       @PluginMethod
       fun solve(call: PluginCall) {
           val requestJson = call.getString("requestJson") ?: return call.reject("Missing requestJson")
           Thread {
               try {
                   val responseJson = solveJson(requestJson)
                   val ret = JSObject()
                   ret.put("responseJson", responseJson)
                   call.resolve(ret)
               } catch (e: Exception) {
                   call.reject("Native solver error: ${e.message}", e)
               }
           }.start()
       }
   }
   ```
4. Register `SureTricksNativePlugin::class.java` in `MainActivity.kt`, then run **Build → Build Bundle(s) / APK(s) → Build APK(s)** (or `./gradlew assembleRelease`) to produce your `.apk`.

---

## Re-syncing After Web Updates

Whenever you update `web/src/`:

```bash
cd web
npm run build
npx cap sync
```
