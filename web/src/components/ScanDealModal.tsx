import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ClipboardPaste,
  ExternalLink,
  Eye,
  EyeOff,
  ImagePlus,
  KeyRound,
  Keyboard,
  Loader2,
  RefreshCw,
  RotateCw,
  Settings2,
  Sparkles,
  X,
} from 'lucide-react';
import type { PlayerName, ShowcaseAuction, SuitName, TrumpName } from '../types';
import {
  SUITS,
  SUIT_SYMBOL,
  formatCardDisplay,
  isRedSuit,
  validateDeal,
} from '../bridge';
import { hasBuiltinAiProxy } from '../llmNarrator';
import {
  GEMINI_MODEL_OPTIONS,
  type ScannedDeal,
  type VisionSettings,
  hasVisionCredentials,
  loadVisionSettings,
  parseContractTarget,
  projectDealForDeclarer,
  rotateSeatToSouthDeclarer,
  sanitizeContract,
  saveVisionSettings,
  scanDealFromImage,
} from '../vision';

export interface ScanDealModalProps {
  isOpen: boolean;
  initialImage?: Blob | null;
  onClose: () => void;
  onApplyDeal: (deal: ScannedDeal) => void;
  embedded?: boolean;
}

const TRUMP_OPTIONS: TrumpName[] = ['NT', 'S', 'H', 'D', 'C'];
const LEAD_OPTIONS: PlayerName[] = ['W', 'N', 'E', 'S'];

const LEAD_SHORT: Record<PlayerName, string> = {
  W: 'West',
  N: 'North',
  E: 'East',
  S: 'South',
};

function HandMiniPreview({
  suits,
}: {
  suits: Record<SuitName, string[]>;
}) {
  return (
    <div className="hand-preview">
      {SUITS.map((s) => {
        const ranks = suits[s];
        const red = isRedSuit(s);
        return (
          <div key={s} className="hand-preview-suit">
            <span className={`suit-sym ${red ? 'suit-red' : 'suit-black'}`}>
              {SUIT_SYMBOL[s]}
            </span>
            <span className={ranks.length ? 'hand-preview-ranks' : 'hand-preview-void'}>
              {ranks.length ? ranks.join('') : '—'}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export const ScanDealModal: React.FC<ScanDealModalProps> = ({
  isOpen,
  initialImage,
  onClose,
  onApplyDeal,
  embedded = false,
}) => {
  const [settings, setSettings] = useState<VisionSettings>(() => loadVisionSettings());
  const [settingsOpen, setSettingsOpen] = useState<boolean>(
    () => !hasVisionCredentials(loadVisionSettings()),
  );
  const [showKey, setShowKey] = useState(false);

  const [imageBlob, setImageBlob] = useState<Blob | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isScanning, setIsScanning] = useState(false);
  const [scanError, setScanError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  // Editable review state once scanned or entered manually
  const [hasScanned, setHasScanned] = useState(false);
  const [declarer, setDeclarer] = useState<PlayerName>('S');
  const [rawHands, setRawHands] = useState<Partial<Record<PlayerName, string>> | null>(null);
  const [rawLead, setRawLead] = useState<PlayerName | undefined>(undefined);
  const [rawPins, setRawPins] = useState<Partial<Record<PlayerName, string[]>> | undefined>(undefined);
  const [rawAuction, setRawAuction] = useState<ShowcaseAuction | null>(null);
  const [auction, setAuction] = useState<ShowcaseAuction | null>(null);
  const [contract, setContract] = useState('');
  const [showAllFourSeats, setShowAllFourSeats] = useState(false);
  const [rotationSummary, setRotationSummary] = useState<string | null>(null);
  const [north, setNorth] = useState('');
  const [south, setSouth] = useState('');
  const [oppCards, setOppCards] = useState('');
  const [openingLeadInput, setOpeningLeadInput] = useState('');
  const [trump, setTrump] = useState<TrumpName>('NT');
  const [lead, setLead] = useState<PlayerName>('W');
  const [pinnedEast, setPinnedEast] = useState<string[]>([]);
  const [pinnedWest, setPinnedWest] = useState<string[]>([]);
  const [notes, setNotes] = useState('');

  const cameraInputRef = useRef<HTMLInputElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const scanSeqRef = useRef(0);
  const handledInitialRef = useRef<Blob | null>(null);

  const credsReady = hasVisionCredentials(settings);

  // Manage object URL lifecycle for image preview
  useEffect(() => {
    if (!imageBlob) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(imageBlob);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [imageBlob]);

  const runScan = useCallback(
    async (blob: Blob, activeSettings: VisionSettings) => {
      if (!hasVisionCredentials(activeSettings)) {
        setSettingsOpen(true);
        setScanError('Add your Gemini API key below, then click "Scan Image" to read this deal.');
        return;
      }

      const seq = ++scanSeqRef.current;
      setIsScanning(true);
      setScanError(null);

      try {
        const result = await scanDealFromImage(blob, activeSettings);
        if (scanSeqRef.current !== seq) return;

        const origDeclarer = result.originalDeclarer ?? 'S';
        setDeclarer(origDeclarer);
        setRawHands(result.rawHands ?? null);
        setRawLead(result.rawLead);
        setRawPins(result.rawPins);
        setRawAuction(result.rawAuction ?? null);
        setContract(result.contract ?? '');
        const hasFour = Boolean(result.rawHands?.E || result.rawHands?.W);
        setShowAllFourSeats(hasFour);
        if (result.rawHands) {
          const proj = projectDealForDeclarer(
            result.rawHands,
            origDeclarer,
            result.rawLead,
            result.rawPins,
            result.rawAuction,
          );
          setRotationSummary(proj.rotationSummary);
          setAuction(proj.auction);
        } else {
          setRotationSummary(null);
          setAuction(result.auction ?? null);
        }
        setNorth(result.north);
        setSouth(result.south);
        setOppCards(result.oppCards ?? '');
        setTrump(result.trump);
        setLead(result.lead);
        setPinnedEast(result.pinnedEast);
        setPinnedWest(result.pinnedWest);
        setNotes(result.notes);
        setHasScanned(true);
        setSettingsOpen(false);
      } catch (err) {
        if (scanSeqRef.current !== seq) return;
        const message = err instanceof Error ? err.message : 'Failed to scan image.';
        setScanError(message);
      } finally {
        if (scanSeqRef.current === seq) {
          setIsScanning(false);
        }
      }
    },
    [],
  );

  const handleImageSelected = useCallback(
    (blob: Blob) => {
      setImageBlob(blob);
      setScanError(null);
      setHasScanned(false);
      void runScan(blob, settings);
    },
    [runScan, settings],
  );

  // Sync settings and handle initialImage (e.g. from OS Share Target) when modal opens
  useEffect(() => {
    if (!isOpen) {
      scanSeqRef.current++;
      setIsScanning(false);
      return;
    }

    const loaded = loadVisionSettings();
    setSettings(loaded);
    if (!hasVisionCredentials(loaded)) {
      setSettingsOpen(true);
    }

    if (initialImage && initialImage !== handledInitialRef.current) {
      handledInitialRef.current = initialImage;
      setImageBlob(initialImage);
      setScanError(null);
      setHasScanned(false);
      void runScan(initialImage, loaded);
    }
  }, [isOpen, initialImage, runScan]);

  // Listen for Cmd/Ctrl+V paste and Escape key while modal is open
  useEffect(() => {
    if (!isOpen) return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };

    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of Array.from(items)) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            handleImageSelected(file);
            return;
          }
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('paste', onPaste);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('paste', onPaste);
    };
  }, [isOpen, onClose, handleImageSelected]);

  const handlePasteButton = async () => {
    setScanError(null);
    if (!navigator.clipboard || typeof navigator.clipboard.read !== 'function') {
      setScanError('Clipboard image reading is not supported in this browser. Press Ctrl+V / ⌘V instead.');
      return;
    }
    try {
      const clipboardItems = await navigator.clipboard.read();
      for (const item of clipboardItems) {
        const imageType = item.types.find((t) => t.startsWith('image/'));
        if (imageType) {
          const blob = await item.getType(imageType);
          handleImageSelected(blob);
          return;
        }
      }
      setScanError('No image found on clipboard. Copy a screenshot first, then tap Paste.');
    } catch (err) {
      const msg =
        err instanceof Error && err.name === 'NotAllowedError'
          ? 'Clipboard permission denied. You can press Ctrl+V / ⌘V anywhere in this dialog instead.'
          : 'Could not read image from clipboard. Try pressing Ctrl+V / ⌘V or choosing a file.';
      setScanError(msg);
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      handleImageSelected(file);
    }
    // Reset input value so selecting the same photo twice still triggers onChange
    e.target.value = '';
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = Array.from(e.dataTransfer.files).find((f) => f.type.startsWith('image/'));
    if (file) {
      handleImageSelected(file);
    }
  };

  const updateSettings = (patch: Partial<VisionSettings>) => {
    const next: VisionSettings = { ...settings, ...patch };
    setSettings(next);
    saveVisionSettings(next);
  };

  const validation = useMemo(() => {
    if (!hasScanned) return null;
    return validateDeal(north, south, oppCards.trim() ? oppCards : undefined);
  }, [hasScanned, north, south, oppCards]);

  // Filter pinned cards to those actually belonging to opponents when valid
  const oppSet = useMemo(
    () => new Set(validation?.oppCards ?? []),
    [validation],
  );

  const parsedOpeningLead = useMemo<{ code: string | null; error: string | null }>(() => {
    const raw = openingLeadInput.trim().toUpperCase();
    if (!raw) return { code: null, error: null };
    const norm = raw
      .replace(/♠/g, 'S')
      .replace(/♥/g, 'H')
      .replace(/♦/g, 'D')
      .replace(/♣/g, 'C')
      .replace(/10/g, 'T')
      .replace(/\s+/g, '');
    let suit: string | null = null;
    let rank: string | null = null;
    const m1 = norm.match(/^([SHDC])([AKQJT2-9])$/);
    const m2 = norm.match(/^([AKQJT2-9])([SHDC])$/);
    if (m1) {
      suit = m1[1];
      rank = m1[2];
    } else if (m2) {
      rank = m2[1];
      suit = m2[2];
    } else {
      return { code: null, error: 'Use a card like S4, ♠4, HK, or ♦T' };
    }
    const code = `${suit}${rank}`;
    if (validation?.valid && !oppSet.has(code)) {
      return { code: null, error: `${code} is in North/South (must be an opponent card)` };
    }
    return { code, error: null };
  }, [openingLeadInput, validation?.valid, oppSet]);

  const handleOpenManualEntry = () => {
    setScanError(null);
    setSettingsOpen(false);
    setHasScanned(true);
    setNotes('');
  };

  const hasEwHands = Boolean(rawHands?.E && rawHands?.W);

  const handleSelectDeclarer = (nextDeclarer: PlayerName) => {
    if (nextDeclarer === declarer) return;
    if (rawHands && (rawHands[nextDeclarer] || showAllFourSeats)) {
      const proj = projectDealForDeclarer(rawHands, nextDeclarer, rawLead, rawPins, rawAuction);
      setDeclarer(nextDeclarer);
      setNorth(proj.north);
      setSouth(proj.south);
      setLead(proj.lead);
      setPinnedEast(proj.pinnedEast);
      setPinnedWest(proj.pinnedWest);
      setAuction(proj.auction);
      setRotationSummary(proj.rotationSummary);
      return;
    }
    // 2-hand fallback (N/S only): allow 180° swap between North and South
    if ((declarer === 'S' && nextDeclarer === 'N') || (declarer === 'N' && nextDeclarer === 'S')) {
      setDeclarer(nextDeclarer);
      setNorth(south);
      setSouth(north);
      setLead(rotateSeatToSouthDeclarer(lead, 'N'));
      setPinnedEast(pinnedWest);
      setPinnedWest(pinnedEast);
      if (rawAuction) {
        setAuction({
          dealer: rotateSeatToSouthDeclarer(rawAuction.dealer, nextDeclarer),
          bids: [...rawAuction.bids],
        });
      }
      setRotationSummary(
        nextDeclarer === 'N'
          ? 'Rotated North → South (Declarer), South → North (Dummy), East → West (LHO)'
          : null,
      );
    }
  };

  const handleEditRawSeat = (seat: PlayerName, value: string) => {
    const nextRaw: Partial<Record<PlayerName, string>> = {
      N: rawHands?.N ?? north,
      S: rawHands?.S ?? south,
      E: rawHands?.E ?? '',
      W: rawHands?.W ?? '',
      [seat]: value,
    };
    setRawHands(nextRaw);
    const proj = projectDealForDeclarer(nextRaw, declarer, rawLead, rawPins, rawAuction);
    setNorth(proj.north);
    setSouth(proj.south);
    setRotationSummary(proj.rotationSummary);
  };

  const handleApply = () => {
    if (!validation?.valid) return;
    if (parsedOpeningLead.error) return;
    const cleanedEast = pinnedEast.filter((c) => oppSet.has(c));
    const cleanedWest = pinnedWest.filter((c) => oppSet.has(c) && !cleanedEast.includes(c));
    const cleanContract = sanitizeContract(contract);
    const parsedTarget = parseContractTarget(cleanContract);
    const openingLead = parsedOpeningLead.code ?? undefined;
    const effectiveLead: PlayerName =
      openingLead && lead !== 'W' && lead !== 'E' ? 'W' : lead;
    onApplyDeal({
      north: north.trim(),
      south: south.trim(),
      ...(oppCards.trim() ? { oppCards: oppCards.trim() } : {}),
      trump,
      lead: effectiveLead,
      ...(openingLead ? { openingLead } : {}),
      pinnedEast: cleanedEast,
      pinnedWest: cleanedWest,
      ...(cleanContract ? { contract: cleanContract } : {}),
      ...(parsedTarget !== undefined ? { target: parsedTarget } : {}),
      ...(auction && auction.bids.length > 0 ? { auction } : {}),
      notes,
    });
    onClose();
  };

  if (!isOpen && !embedded) return null;

  const showOppCardsField =
    Boolean(oppCards.trim()) ||
    (hasScanned &&
      validation !== null &&
      validation.north.cards.length > 0 &&
      validation.north.cards.length < 13);

  const shell = (
    <div
      style={
        embedded
          ? {
              width: '100%',
              display: 'flex',
              flexDirection: 'column',
              background: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-md)',
              overflow: 'hidden',
            }
          : {
              width: '100%',
              maxWidth: '580px',
              maxHeight: 'calc(100dvh - 28px)',
              display: 'flex',
              flexDirection: 'column',
              background: 'var(--bg-surface)',
              border: '1px solid var(--border-strong)',
              borderRadius: 'var(--radius-lg)',
              boxShadow: '0 24px 64px rgba(0, 0, 0, 0.65), 0 0 0 1px rgba(52, 211, 153, 0.12)',
              overflow: 'hidden',
            }
      }
    >
        {/* Header */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '12px',
            padding: '14px 16px',
            borderBottom: '1px solid var(--border-subtle)',
            background: 'rgba(15, 23, 42, 0.75)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', minWidth: 0 }}>
            <div
              style={{
                width: '32px',
                height: '32px',
                borderRadius: '8px',
                background: 'var(--emerald-bg)',
                border: '1px solid var(--emerald-border)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: 'var(--emerald-400)',
                flexShrink: 0,
              }}
            >
              <Sparkles size={16} />
            </div>
            <div style={{ minWidth: 0 }}>
              <h2
                id="scan-deal-modal-title"
                style={{
                  margin: 0,
                  fontSize: '15px',
                  fontWeight: 700,
                  color: 'var(--text-primary)',
                  letterSpacing: '-0.01em',
                }}
              >
                Scan Bridge Deal
              </h2>
              <p
                style={{
                  margin: '1px 0 0',
                  fontSize: '12px',
                  color: 'var(--text-secondary)',
                }}
              >
                Photo of cards, BBO / Funbridge screenshot, or book diagram
              </p>
            </div>
          </div>

          <button
            type="button"
            className="hud-icon-btn"
            onClick={onClose}
            aria-label="Close modal"
            title="Close (Esc)"
          >
            <X size={16} />
          </button>
        </div>

        {/* Scrollable Body */}
        <div
          style={{
            padding: '14px 16px',
            overflowY: 'auto',
            display: 'flex',
            flexDirection: 'column',
            gap: '14px',
          }}
        >
          {/* Collapsible Gemini API Settings */}
          {/* Collapsible Gemini Vision Settings (hidden by default when built-in proxy is active) */}
          {(!hasBuiltinAiProxy() || settingsOpen) && (
          <div
            style={{
              background: 'rgba(9, 15, 28, 0.72)',
              border: `1px solid ${credsReady ? 'var(--border-subtle)' : 'var(--emerald-border)'}`,
              borderRadius: 'var(--radius-md)',
              overflow: 'hidden',
            }}
          >
            <button
              type="button"
              onClick={() => setSettingsOpen((prev) => !prev)}
              style={{
                width: '100%',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '8px',
                padding: '9px 12px',
                background: 'transparent',
                border: 'none',
                cursor: 'pointer',
                color: 'var(--text-primary)',
                fontSize: '12.5px',
                fontWeight: 600,
              }}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '7px' }}>
                <Settings2 size={14} style={{ color: 'var(--emerald-400)' }} />
                Gemini Vision Settings
                {credsReady ? (
                  <span className="badge badge-emerald" style={{ fontSize: '10.5px', padding: '1px 7px' }}>
                    {settings.proxyUrl?.trim() ? 'Proxy Ready' : 'Key Saved'}
                  </span>
                ) : (
                  <span
                    className="badge"
                    style={{
                      fontSize: '10.5px',
                      padding: '1px 7px',
                      background: 'var(--east-bg)',
                      borderColor: 'var(--east-border)',
                      color: 'var(--amber-400)',
                    }}
                  >
                    API Key Needed
                  </span>
                )}
              </span>
              {settingsOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
            </button>

            {settingsOpen && (
              <div
                style={{
                  padding: '0 12px 12px',
                  borderTop: '1px solid var(--border-subtle)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '10px',
                }}
              >
                <div style={{ marginTop: '10px' }}>
                  <div className="field-label">
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                      <KeyRound size={12} />
                      Gemini API Key
                    </span>
                    <a
                      href="https://aistudio.google.com/apikey"
                      target="_blank"
                      rel="noopener noreferrer"
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '4px',
                        color: 'var(--emerald-400)',
                        textDecoration: 'none',
                        fontSize: '11.5px',
                        fontWeight: 600,
                      }}
                    >
                      Get free key in Google AI Studio
                      <ExternalLink size={11} />
                    </a>
                  </div>
                  <div style={{ position: 'relative', display: 'flex', gap: '6px' }}>
                    <input
                      type={showKey ? 'text' : 'password'}
                      className="text-input mono"
                      value={settings.apiKey}
                      onChange={(e) => updateSettings({ apiKey: e.target.value })}
                      placeholder="AIzaSy..."
                      autoComplete="off"
                      spellCheck={false}
                      style={{ paddingRight: '38px' }}
                    />
                    <button
                      type="button"
                      onClick={() => setShowKey((s) => !s)}
                      aria-label={showKey ? 'Hide API key' : 'Show API key'}
                      style={{
                        position: 'absolute',
                        right: '6px',
                        top: '50%',
                        transform: 'translateY(-50%)',
                        background: 'transparent',
                        border: 'none',
                        color: 'var(--text-secondary)',
                        cursor: 'pointer',
                        padding: '4px',
                        display: 'inline-flex',
                      }}
                    >
                      {showKey ? <EyeOff size={15} /> : <Eye size={15} />}
                    </button>
                  </div>
                  <p style={{ margin: '5px 0 0', fontSize: '11px', color: 'var(--text-muted)' }}>
                    Stored only in your browser&apos;s localStorage and sent directly to Google&apos;s Gemini API.
                  </p>
                </div>

                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))',
                    gap: '10px',
                  }}
                >
                  <div>
                    <label className="field-label" htmlFor="vision-model-select">
                      Model
                    </label>
                    <select
                      id="vision-model-select"
                      className="select-input"
                      value={settings.model}
                      onChange={(e) => updateSettings({ model: e.target.value })}
                    >
                      {GEMINI_MODEL_OPTIONS.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="field-label" htmlFor="vision-proxy-input">
                      Custom Proxy URL (optional)
                    </label>
                    <input
                      id="vision-proxy-input"
                      type="url"
                      className="text-input"
                      value={settings.proxyUrl ?? ''}
                      onChange={(e) => updateSettings({ proxyUrl: e.target.value || undefined })}
                      placeholder="https://your-proxy.example/gemini"
                      spellCheck={false}
                    />
                  </div>
                </div>

                {imageBlob && credsReady && !isScanning && (
                  <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => void runScan(imageBlob, settings)}
                    >
                      <Sparkles size={13} />
                      Scan Image Now
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
          )}

          {/* Hidden File Inputs */}
          <input
            ref={cameraInputRef}
            type="file"
            accept="image/*"
            capture="environment"
            onChange={handleFileInputChange}
            style={{ display: 'none' }}
          />
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleFileInputChange}
            style={{ display: 'none' }}
          />

          {/* Three Effortless Input Triggers + Drop Zone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            style={{
              padding: '12px',
              borderRadius: 'var(--radius-md)',
              border: `1.5px dashed ${isDragging ? 'var(--emerald-400)' : 'var(--border-strong)'}`,
              background: isDragging ? 'rgba(16, 185, 129, 0.1)' : 'rgba(9, 15, 28, 0.55)',
              transition: 'border-color 0.15s ease, background-color 0.15s ease',
            }}
          >
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
                gap: '8px',
              }}
            >
              <button
                type="button"
                className="btn"
                disabled={isScanning}
                onClick={() => cameraInputRef.current?.click()}
                style={{
                  flexDirection: 'column',
                  gap: '5px',
                  padding: '10px 8px',
                  whiteSpace: 'normal',
                  textAlign: 'center',
                }}
              >
                <Camera size={18} style={{ color: 'var(--emerald-400)' }} />
                <span style={{ fontSize: '12px', fontWeight: 600 }}>Take Photo</span>
              </button>

              <button
                type="button"
                className="btn"
                disabled={isScanning}
                onClick={() => fileInputRef.current?.click()}
                style={{
                  flexDirection: 'column',
                  gap: '5px',
                  padding: '10px 8px',
                  whiteSpace: 'normal',
                  textAlign: 'center',
                }}
              >
                <ImagePlus size={18} style={{ color: 'var(--emerald-400)' }} />
                <span style={{ fontSize: '12px', fontWeight: 600 }}>Choose Photo</span>
              </button>

              <button
                type="button"
                className="btn"
                disabled={isScanning}
                onClick={() => void handlePasteButton()}
                style={{
                  flexDirection: 'column',
                  gap: '5px',
                  padding: '10px 8px',
                  whiteSpace: 'normal',
                  textAlign: 'center',
                }}
              >
                <ClipboardPaste size={18} style={{ color: 'var(--emerald-400)' }} />
                <span style={{ fontSize: '12px', fontWeight: 600 }}>Paste Image</span>
              </button>
            </div>
            <p
              style={{
                margin: '8px 0 0',
                textAlign: 'center',
                fontSize: '11.5px',
                color: 'var(--text-muted)',
              }}
            >
              Tip: Press <kbd style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>Ctrl+V</kbd> /{' '}
              <kbd style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>⌘V</kbd> or drag &amp; drop a screenshot anywhere here.
            </p>
            {!hasScanned && (
              <div style={{ marginTop: '10px', display: 'flex', justifyContent: 'center', gap: '10px', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={handleOpenManualEntry}
                  style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}
                >
                  <Keyboard size={14} />
                  <span>Enter Deal Manually (no AI needed)</span>
                </button>
                {hasBuiltinAiProxy() && !settingsOpen && (
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    onClick={() => setSettingsOpen(true)}
                    style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}
                  >
                    Use own API key
                  </button>
                )}
              </div>
            )}
          </div>

          {/* Image Preview & Animated Scanning State */}
          {previewUrl && (
            <div
              style={{
                position: 'relative',
                borderRadius: 'var(--radius-md)',
                overflow: 'hidden',
                border: `1px solid ${isScanning ? 'var(--emerald-400)' : 'var(--border-subtle)'}`,
                background: '#050914',
                boxShadow: isScanning ? '0 0 24px rgba(16, 185, 129, 0.22)' : 'none',
              }}
            >
              <img
                src={previewUrl}
                alt="Bridge deal to scan"
                style={{
                  display: 'block',
                  width: '100%',
                  maxHeight: '210px',
                  objectFit: 'contain',
                  opacity: isScanning ? 0.55 : 1,
                  transition: 'opacity 0.2s ease',
                }}
              />

              {isScanning ? (
                <div
                  style={{
                    position: 'absolute',
                    inset: 0,
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '8px',
                    background: 'rgba(6, 18, 28, 0.58)',
                    backdropFilter: 'blur(2px)',
                  }}
                >
                  <Loader2 size={28} className="spin" style={{ color: 'var(--emerald-400)' }} />
                  <span
                    style={{
                      fontSize: '13px',
                      fontWeight: 600,
                      color: '#ecfdf5',
                      textShadow: '0 1px 4px rgba(0,0,0,0.6)',
                    }}
                  >
                    Reading cards with Gemini Vision…
                  </span>
                </div>
              ) : (
                <div
                  style={{
                    position: 'absolute',
                    top: '8px',
                    right: '8px',
                    display: 'flex',
                    gap: '6px',
                  }}
                >
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => imageBlob && void runScan(imageBlob, settings)}
                    style={{
                      background: 'rgba(9, 15, 28, 0.86)',
                      backdropFilter: 'blur(6px)',
                    }}
                  >
                    <RefreshCw size={12} />
                    Rescan
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Scan Error Banner */}
          {scanError && (
            <div
              className="alert alert-error"
              style={{
                marginTop: 0,
                display: 'flex',
                flexDirection: 'column',
                gap: '8px',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
                <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: '1px' }} />
                <span>{scanError}</span>
              </div>
              {!hasScanned && (
                <div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={handleOpenManualEntry}
                    style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}
                  >
                    <Keyboard size={13} />
                    <span>Enter Deal Manually Instead</span>
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Review & Edit Step */}
          {hasScanned && !isScanning && (
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
                paddingTop: '12px',
                borderTop: '1px solid var(--border-subtle)',
              }}
            >
              {/* Gemini Notes */}
              {notes && (
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'flex-start',
                    gap: '8px',
                    padding: '9px 11px',
                    borderRadius: 'var(--radius-sm)',
                    background: 'rgba(16, 185, 129, 0.09)',
                    border: '1px solid rgba(52, 211, 153, 0.28)',
                    fontSize: '12px',
                    color: '#d1fae5',
                  }}
                >
                  <Sparkles size={14} style={{ color: 'var(--emerald-400)', flexShrink: 0, marginTop: '2px' }} />
                  <span>{notes}</span>
                </div>
              )}

              {/* Declarer & Dummy Rotation Selector (rotates chosen seat to South) */}
              <div>
                <div className="field-label">
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                    <RotateCw size={12} />
                    Declarer &amp; Dummy (rotates to S / N)
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    style={{ fontSize: '11px', padding: '2px 7px' }}
                    onClick={() => setShowAllFourSeats((v) => !v)}
                  >
                    {showAllFourSeats ? 'Hide E/W inputs' : 'Edit all 4 seats (N/E/S/W)'}
                  </button>
                </div>
                <div className="segmented">
                  {(
                    [
                      { seat: 'S' as PlayerName, label: 'S (N)' },
                      { seat: 'N' as PlayerName, label: 'N (S)' },
                      { seat: 'E' as PlayerName, label: 'E (W)' },
                      { seat: 'W' as PlayerName, label: 'W (E)' },
                    ] as const
                  ).map(({ seat, label }) => {
                    const seatAvailable =
                      showAllFourSeats ||
                      seat === 'S' ||
                      seat === 'N' ||
                      hasEwHands ||
                      Boolean(rawHands?.[seat]);
                    return (
                      <button
                        key={seat}
                        type="button"
                        className={`seg-btn ${declarer === seat ? 'active' : ''}`}
                        disabled={!seatAvailable}
                        onClick={() => handleSelectDeclarer(seat)}
                        title={
                          seatAvailable
                            ? `Rotate so ${LEAD_SHORT[seat]} is Declarer (South)`
                            : `Toggle "Edit all 4 seats" or scan a 4-hand diagram to declare as ${LEAD_SHORT[seat]}`
                        }
                      >
                        {label}
                      </button>
                    );
                  })}
                </div>
                {rotationSummary && (
                  <p
                    style={{
                      margin: '5px 0 0',
                      fontSize: '11.5px',
                      color: '#93c5fd',
                    }}
                  >
                    {rotationSummary}
                  </p>
                )}
              </div>

              {/* Optional Full 4-Seat Compass Editor (N, E, S, W as printed) */}
              {showAllFourSeats && (
                <div
                  style={{
                    padding: '10px 12px',
                    borderRadius: 'var(--radius-sm)',
                    background: 'rgba(10, 16, 29, 0.72)',
                    border: '1px solid var(--border-subtle)',
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
                    gap: '8px',
                  }}
                >
                  {(['N', 'E', 'S', 'W'] as PlayerName[]).map((seat) => (
                    <div key={seat}>
                      <div className="field-label" style={{ marginBottom: '3px' }}>
                        <label htmlFor={`raw-seat-${seat}`}>
                          {LEAD_SHORT[seat]}
                          {declarer === seat ? ' (Declarer)' : ''}
                        </label>
                      </div>
                      <input
                        id={`raw-seat-${seat}`}
                        type="text"
                        className="text-input mono"
                        value={rawHands?.[seat] ?? (seat === 'N' ? north : seat === 'S' ? south : '')}
                        onChange={(e) => handleEditRawSeat(seat, e.target.value)}
                        placeholder="S.H.D.C"
                        spellCheck={false}
                        autoCapitalize="characters"
                        autoCorrect="off"
                        autoComplete="off"
                      />
                    </div>
                  ))}
                </div>
              )}

              {/* Imported Contract & Auction Summary (if visible in image) */}
              {(contract || (auction && auction.bids.length > 0)) && (
                <div
                  style={{
                    padding: '9px 11px',
                    borderRadius: 'var(--radius-sm)',
                    background: 'rgba(15, 23, 42, 0.65)',
                    border: '1px solid var(--border-subtle)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '6px',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
                    <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-primary)' }}>
                      Contract &amp; Auction
                    </span>
                    <input
                      type="text"
                      className="text-input mono"
                      style={{ width: '88px', padding: '3px 7px', fontSize: '12px' }}
                      value={contract}
                      onChange={(e) => {
                        const val = e.target.value;
                        setContract(val);
                        const clean = sanitizeContract(val);
                        if (clean) {
                          if (clean.includes('NT')) setTrump('NT');
                          else if (clean.includes('♠')) setTrump('S');
                          else if (clean.includes('♥')) setTrump('H');
                          else if (clean.includes('♦')) setTrump('D');
                          else if (clean.includes('♣')) setTrump('C');
                        }
                      }}
                      placeholder="e.g. 4♠"
                      aria-label="Contract"
                    />
                  </div>
                  {auction && auction.bids.length > 0 && (
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px', fontSize: '12px', color: 'var(--text-secondary)' }}>
                      <span>
                        Dealer {auction.dealer}: {auction.bids.join(' – ')}
                      </span>
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        style={{ padding: '1px 6px', fontSize: '11px' }}
                        onClick={() => {
                          setAuction(null);
                          setRawAuction(null);
                        }}
                      >
                        Clear
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* North Hand */}
              <div>
                <div className="field-label">
                  <label htmlFor="scan-north-input">North (Dummy) — S.H.D.C</label>
                  {validation && (
                    <span
                      className={`badge ${
                        validation.north.error
                          ? 'badge-danger'
                          : validation.north.cards.length === 13
                            ? 'badge-emerald'
                            : ''
                      }`}
                    >
                      {validation.north.cards.length} cards · {validation.north.hcp} HCP
                    </span>
                  )}
                </div>
                <input
                  id="scan-north-input"
                  type="text"
                  className="text-input mono"
                  value={north}
                  onChange={(e) => setNorth(e.target.value)}
                  placeholder="AKQ2.JT9.876.543"
                  spellCheck={false}
                />
                {validation && !validation.north.error && (
                  <HandMiniPreview suits={validation.north.suits} />
                )}
              </div>

              {/* South Hand */}
              <div>
                <div className="field-label">
                  <label htmlFor="scan-south-input">South (Declarer) — S.H.D.C</label>
                  {validation && (
                    <span
                      className={`badge ${
                        validation.south.error
                          ? 'badge-danger'
                          : validation.south.cards.length === 13
                            ? 'badge-emerald'
                            : ''
                      }`}
                    >
                      {validation.south.cards.length} cards · {validation.south.hcp} HCP
                    </span>
                  )}
                </div>
                <input
                  id="scan-south-input"
                  type="text"
                  className="text-input mono"
                  value={south}
                  onChange={(e) => setSouth(e.target.value)}
                  placeholder="543.AK2.KQ2.AK2"
                  spellCheck={false}
                />
                {validation && !validation.south.error && (
                  <HandMiniPreview suits={validation.south.suits} />
                )}
              </div>

              {/* Opponents Pool (only for partial endgames) */}
              {showOppCardsField && (
                <div>
                  <div className="field-label">
                    <label htmlFor="scan-opp-input">Opponents Pool (E+W, Endgame)</label>
                    <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      Leave blank for 13-card deals
                    </span>
                  </div>
                  <input
                    id="scan-opp-input"
                    type="text"
                    className="text-input mono"
                    value={oppCards}
                    onChange={(e) => setOppCards(e.target.value)}
                    placeholder="Combined E+W cards in S.H.D.C"
                    spellCheck={false}
                  />
                </div>
              )}

              {/* Trump & Lead Selectors */}
              <div className="contract-row" style={{ marginTop: 0 }}>
                <div>
                  <div className="field-label">
                    <span>Trump Suit</span>
                  </div>
                  <div className="segmented">
                    {TRUMP_OPTIONS.map((t) => {
                      const red = t === 'H' || t === 'D';
                      return (
                        <button
                          key={t}
                          type="button"
                          className={`seg-btn ${trump === t ? 'active' : ''} ${red ? 'suit-red' : ''}`}
                          onClick={() => setTrump(t)}
                        >
                          {t === 'NT' ? 'NT' : SUIT_SYMBOL[t]}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div>
                  <div className="field-label">
                    <span>On Lead</span>
                  </div>
                  <div className="segmented">
                    {LEAD_OPTIONS.map((p) => (
                      <button
                        key={p}
                        type="button"
                        className={`seg-btn ${lead === p ? 'active' : ''}`}
                        onClick={() => setLead(p)}
                        title={LEAD_SHORT[p]}
                      >
                        {p}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Optional Opening Lead Card */}
              <div>
                <div className="field-label">
                  <span>Opening Lead (optional)</span>
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    e.g. S4, ♠4, HK (or pick on table)
                  </span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <input
                    type="text"
                    className="text-input mono"
                    value={openingLeadInput}
                    onChange={(e) => setOpeningLeadInput(e.target.value)}
                    placeholder="S4"
                    spellCheck={false}
                    style={{ maxWidth: '120px' }}
                  />
                  {parsedOpeningLead.code && (() => {
                    const f = formatCardDisplay(parsedOpeningLead.code);
                    const red = isRedSuit(f.suit);
                    const leader = lead === 'E' ? 'East' : 'West';
                    return (
                      <span
                        className="card-chip pin-west"
                        style={{ height: '26px', fontSize: '12px', cursor: 'default' }}
                      >
                        <span className={red ? 'suit-red' : 'suit-black'}>
                          {f.symbol}
                          {f.rank}
                        </span>
                        <span style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>
                          led by {leader}
                        </span>
                      </span>
                    );
                  })()}
                  {parsedOpeningLead.error && (
                    <span style={{ fontSize: '11.5px', color: 'var(--rose-400)' }}>
                      {parsedOpeningLead.error}
                    </span>
                  )}
                </div>
              </div>

              {/* Detected Pinned Cards */}
              {(pinnedEast.length > 0 || pinnedWest.length > 0) && (
                <div
                  style={{
                    padding: '9px 11px',
                    borderRadius: 'var(--radius-sm)',
                    background: 'rgba(10, 16, 29, 0.7)',
                    border: '1px solid var(--border-subtle)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '7px',
                  }}
                >
                  <div className="field-label" style={{ marginBottom: 0 }}>
                    <span>Detected Defender Clues</span>
                    <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      Click a card to remove
                    </span>
                  </div>

                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                    {pinnedWest.map((card) => {
                      const f = formatCardDisplay(card);
                      const red = isRedSuit(f.suit);
                      return (
                        <button
                          key={`W-${card}`}
                          type="button"
                          className="card-chip pin-west"
                          onClick={() => setPinnedWest((prev) => prev.filter((c) => c !== card))}
                          title="Remove West pinned card"
                          style={{ height: '26px', fontSize: '12px' }}
                        >
                          <span className={red ? 'suit-red' : 'suit-black'}>
                            {f.symbol}
                            {f.rank}
                          </span>
                          <span className="card-chip-badge west">W</span>
                        </button>
                      );
                    })}

                    {pinnedEast.map((card) => {
                      const f = formatCardDisplay(card);
                      const red = isRedSuit(f.suit);
                      return (
                        <button
                          key={`E-${card}`}
                          type="button"
                          className="card-chip pin-east"
                          onClick={() => setPinnedEast((prev) => prev.filter((c) => c !== card))}
                          title="Remove East pinned card"
                          style={{ height: '26px', fontSize: '12px' }}
                        >
                          <span className={red ? 'suit-red' : 'suit-black'}>
                            {f.symbol}
                            {f.rank}
                          </span>
                          <span className="card-chip-badge east">E</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Live Deal Validation Status */}
              {validation && !validation.valid && (
                <div className="alert alert-error" style={{ marginTop: 0 }}>
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: '1px' }} />
                  <span>{validation.error}</span>
                </div>
              )}

              {validation && validation.valid && (
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '7px',
                    fontSize: '12px',
                    color: 'var(--emerald-400)',
                  }}
                >
                  <CheckCircle2 size={15} />
                  <span>
                    Valid {validation.handSize}-card deal ready to solve (Combined N/S:{' '}
                    {validation.north.hcp + validation.south.hcp} HCP, Opponents: {validation.oppHcp}{' '}
                    HCP).
                  </span>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: embedded ? 'flex-end' : 'space-between',
            gap: '10px',
            padding: '12px 16px',
            borderTop: '1px solid var(--border-subtle)',
            background: 'rgba(15, 23, 42, 0.75)',
          }}
        >
          {!embedded && (
            <button type="button" className="btn btn-ghost" onClick={onClose}>
              Cancel
            </button>
          )}

          <button
            type="button"
            className="btn btn-primary"
            disabled={!validation?.valid || isScanning}
            onClick={handleApply}
          >
            <Sparkles size={15} />
            Load onto Table &amp; Solve
          </button>
        </div>
      </div>
  );

  if (embedded) return shell;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="scan-deal-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 100,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '14px',
        backgroundColor: 'rgba(3, 7, 18, 0.78)',
        backdropFilter: 'blur(8px)',
        WebkitBackdropFilter: 'blur(8px)',
      }}
    >
      {shell}
    </div>
  );
};
