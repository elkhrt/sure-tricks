// Capacitor configuration for iOS & Android native shells.
// Compatible with `@capacitor/cli` CapacitorConfig without requiring it at web-only build time.
interface CapacitorConfig {
  appId: string;
  appName: string;
  webDir: string;
  server?: {
    androidScheme?: string;
    iosScheme?: string;
  };
  ios?: {
    contentInset?: 'automatic' | 'scrollableAxes' | 'never' | 'always';
    backgroundColor?: string;
  };
  android?: {
    backgroundColor?: string;
  };
}

const config: CapacitorConfig = {
  appId: 'com.suretricks.bridge',
  appName: 'Sure Tricks',
  webDir: 'dist',
  server: {
    androidScheme: 'https',
    iosScheme: 'capacitor',
  },
  ios: {
    contentInset: 'automatic',
    backgroundColor: '#0f172a',
  },
  android: {
    backgroundColor: '#0f172a',
  },
};

export default config;
