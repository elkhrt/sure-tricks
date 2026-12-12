const SHARED_CACHE = 'sure-tricks-shared';
const SHARED_IMAGE_KEY = '/shared-image';

/**
 * Registers the PWA Service Worker (`/sw.js`) for offline caching and Web Share Target support.
 * Safe to call on app startup; no-ops in unsupported browsers or Capacitor native shells.
 */
export async function registerServiceWorker(): Promise<ServiceWorkerRegistration | null> {
  if (typeof window === 'undefined' || !('serviceWorker' in navigator)) {
    return null;
  }

  // Skip SW registration inside Capacitor native WebView where assets are bundled locally
  const cap = (window as Window & { Capacitor?: { isNativePlatform?: () => boolean } }).Capacitor;
  if (cap?.isNativePlatform?.()) {
    return null;
  }

  try {
    return await navigator.serviceWorker.register('./sw.js', { scope: './' });
  } catch (err) {
    console.warn('[PWA] Service worker registration failed:', err);
    return null;
  }
}

/**
 * Checks if the app was launched via the Web Share Target API (`/?shared=1`).
 * If so, reads the shared screenshot Blob from Cache Storage (`sure-tricks-shared` at `/shared-image`),
 * removes it from cache, cleans the `?shared=1` query parameter from the URL, and returns the Blob.
 */
export async function consumeSharedImage(): Promise<Blob | null> {
  if (typeof window === 'undefined') {
    return null;
  }

  const url = new URL(window.location.href);
  if (url.searchParams.get('shared') !== '1') {
    return null;
  }

  // Clean the `?shared=1` query param immediately so refreshes don't re-trigger
  url.searchParams.delete('shared');
  const cleanUrl = `${url.pathname}${url.search}${url.hash}`;
  window.history.replaceState(null, '', cleanUrl || '/');

  if (!('caches' in window)) {
    return null;
  }

  try {
    const cache = await caches.open(SHARED_CACHE);
    const response = await cache.match(SHARED_IMAGE_KEY);
    if (!response) {
      return null;
    }
    const blob = await response.blob();
    await cache.delete(SHARED_IMAGE_KEY);
    return blob;
  } catch (err) {
    console.warn('[PWA] Failed to consume shared image:', err);
    return null;
  }
}
