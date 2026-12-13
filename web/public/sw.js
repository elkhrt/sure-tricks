const SHELL_CACHE = 'sure-tricks-shell-v14';
const SHARED_CACHE = 'sure-tricks-shared';
const SHARED_IMAGE_KEY = '/shared-image';

const PRECACHE_URLS = [
  './',
  './index.html',
  './manifest.webmanifest',
  './icon.svg',
  './icon-192.png',
  './icon-512.png',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(SHELL_CACHE)
      .then((cache) => cache.addAll(PRECACHE_URLS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key.startsWith('sure-tricks-shell-') && key !== SHELL_CACHE)
            .map((key) => caches.delete(key))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);

  // Web Share Target API: receive shared screenshot via POST .../share-target
  if (event.request.method === 'POST' && url.pathname.endsWith('/share-target')) {
    event.respondWith(
      (async () => {
        try {
          const formData = await event.request.formData();
          const image = formData.get('image');
          if (image instanceof Blob) {
            const cache = await caches.open(SHARED_CACHE);
            await cache.put(
              SHARED_IMAGE_KEY,
              new Response(image, {
                headers: {
                  'Content-Type': image.type || 'image/png',
                },
              })
            );
          }
        } catch (err) {
          console.error('[SW] Failed to store shared image:', err);
        }
        return Response.redirect(new URL('./?shared=1', self.registration.scope).href, 303);
      })()
    );
    return;
  }

  // Only cache same-origin GET requests (app shell, JS/CSS bundles, WASM binaries)
  if (event.request.method !== 'GET' || url.origin !== self.location.origin) {
    return;
  }

  // Do not intercept internal shared-image cache key via network
  if (url.pathname === SHARED_IMAGE_KEY) {
    return;
  }

  // Network-first strategy with cache fallback for offline PWA support
  event.respondWith(
    (async () => {
      try {
        const networkResponse = await fetch(event.request);
        if (networkResponse && networkResponse.ok && networkResponse.type === 'basic') {
          const cache = await caches.open(SHELL_CACHE);
          cache.put(event.request, networkResponse.clone());
        }
        return networkResponse;
      } catch {
        const cached = await caches.match(event.request);
        if (cached) {
          return cached;
        }
        if (event.request.mode === 'navigate') {
          const fallback = (await caches.match('./index.html')) || (await caches.match('./'));
          if (fallback) {
            return fallback;
          }
        }
        return new Response('Offline', { status: 503, statusText: 'Offline' });
      }
    })()
  );
});
