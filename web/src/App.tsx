import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Camera, Download, Layers, Play, Share, SlidersHorizontal, Sparkles, X } from 'lucide-react';
import { enumerateAllowedEastShapes, isDeclarerSide, simulatePlay, SUITS, validateDeal } from './bridge';
import { AiSettingsModal } from './components/AiSettingsModal';
import { ConstraintsPanel } from './components/ConstraintsPanel';
import { DealEditor } from './components/DealEditor';
import { DealPickerDrawer, SHOWCASE_DEALS } from './components/DealPickerDrawer';
import { PlayExplorer } from './components/PlayExplorer';
import { ScanDealModal } from './components/ScanDealModal';
import {
  AI_PROVIDER_PRESETS,
  hasBuiltinAiProxy,
  isAiConfigured,
  loadAiConfig,
  type AiConfig,
} from './llmNarrator';
import { isNativeRustAvailable, solveWithNativeRust } from './nativeBridge';
import { PRESET_DEALS } from './presets';
import {
  consumeSharedImage,
  dismissInstallBanner,
  isInstallBannerDismissed,
  isIosSafari,
  isStandaloneMode,
  type BeforeInstallPromptEvent,
} from './pwa';
import type { ScannedDeal } from './vision';
import type {
  MaxProbRequest,
  MaxProbResponse,
  MobileTab,
  PinOwner,
  PlayerName,
  ProgressUpdate,
  ShowcaseDeal,
  SolveRequest,
  SolveResponse,
  TrumpName,
  WorkerRequest,
  WorkerResponse,
} from './types';

function buildPinMap(pinnedEast: string[], pinnedWest: string[]): Record<string, PinOwner> {
  const map: Record<string, PinOwner> = {};
  for (const c of pinnedEast) map[c] = 'E';
  for (const c of pinnedWest) map[c] = 'W';
  return map;
}

export const App: React.FC = () => {
  const initialPreset = PRESET_DEALS[0];

  const [activeTab, setActiveTab] = useState<MobileTab>('play');
  const [mobileDealSubTab, setMobileDealSubTab] = useState<'examples' | 'scan' | 'manual'>('examples');

  const [selectedPresetId, setSelectedPresetId] = useState<string>(initialPreset.id);
  const [north, setNorth] = useState<string>(initialPreset.request.north);
  const [south, setSouth] = useState<string>(initialPreset.request.south);
  const [oppCards, setOppCards] = useState<string>(initialPreset.request.oppCards ?? '');
  const [trump, setTrump] = useState<TrumpName>(initialPreset.request.trump);
  const [lead, setLead] = useState<PlayerName>(initialPreset.request.lead);

  const [pins, setPins] = useState<Record<string, PinOwner>>(() =>
    buildPinMap(initialPreset.request.pinnedEast, initialPreset.request.pinnedWest),
  );
  const [eastSuitMin, setEastSuitMin] = useState<[number, number, number, number]>(
    initialPreset.request.eastSuitMin,
  );
  const [eastSuitMax, setEastSuitMax] = useState<[number, number, number, number]>(
    initialPreset.request.eastSuitMax,
  );
  const [excludedShapes, setExcludedShapes] = useState<string[]>([]);
  const [shapeWeights, setShapeWeights] = useState<Record<string, number>>({});
  const [suitSplitWeights, setSuitSplitWeights] = useState<Record<string, number>>({});

  const [playedCards, setPlayedCards] = useState<string[]>(
    () => [...(initialPreset.request.playedCards ?? [])],
  );
  const [autoDefense, setAutoDefense] = useState<boolean>(true);
  const [isSolving, setIsSolving] = useState<boolean>(false);
  const [progress, setProgress] = useState<ProgressUpdate | null>(null);
  const [result, setResult] = useState<SolveResponse | null>(null);
  const [resultKey, setResultKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [scanOpen, setScanOpen] = useState<boolean>(false);
  const [sharedImage, setSharedImage] = useState<Blob | null>(null);
  const [aiConfig, setAiConfig] = useState<AiConfig>(() => loadAiConfig());
  const [aiSettingsOpen, setAiSettingsOpen] = useState<boolean>(false);
  const [deferredInstallPrompt, setDeferredInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  const [installDismissed, setInstallDismissed] = useState<boolean>(() => isInstallBannerDismissed());
  const [isInstalled, setIsInstalled] = useState<boolean>(() => isStandaloneMode());
  const showIosInstallHint = !isInstalled && !installDismissed && !deferredInstallPrompt && isIosSafari();

  useEffect(() => {
    const onBeforeInstall = (e: Event) => {
      e.preventDefault();
      setDeferredInstallPrompt(e as BeforeInstallPromptEvent);
    };
    const onAppInstalled = () => {
      setDeferredInstallPrompt(null);
      setIsInstalled(true);
    };
    window.addEventListener('beforeinstallprompt', onBeforeInstall);
    window.addEventListener('appinstalled', onAppInstalled);
    return () => {
      window.removeEventListener('beforeinstallprompt', onBeforeInstall);
      window.removeEventListener('appinstalled', onAppInstalled);
    };
  }, []);

  const handleInstallClick = async () => {
    if (!deferredInstallPrompt) return;
    await deferredInstallPrompt.prompt();
    const choice = await deferredInstallPrompt.userChoice;
    if (choice.outcome === 'accepted') {
      setIsInstalled(true);
    }
    setDeferredInstallPrompt(null);
  };

  const handleDismissInstall = () => {
    dismissInstallBanner();
    setInstallDismissed(true);
  };

  const [probTarget, setProbTarget] = useState<number>(6);
  const [isSolvingMaxProb, setIsSolvingMaxProb] = useState<boolean>(false);
  const [maxProbResult, setMaxProbResult] = useState<MaxProbResponse | null>(null);
  const [maxProbResultKey, setMaxProbResultKey] = useState<string | null>(null);
  const [streamingMoveProbs, setStreamingMoveProbs] = useState<Record<string, number> | null>(null);
  const [streamingMoveProbsKey, setStreamingMoveProbsKey] = useState<string | null>(null);
  const [replayTargetCards, setReplayTargetCards] = useState<string[] | null>(null);
  const [replayPausedAtTrickEnd, setReplayPausedAtTrickEnd] = useState(false);
  const isReplayingIntro = replayTargetCards !== null;
  const [maxProbError, setMaxProbError] = useState<string | null>(null);
  const [activeShowcaseDeal, setActiveShowcaseDeal] = useState<ShowcaseDeal | null>(null);
  const [dealPickerOpen, setDealPickerOpen] = useState<boolean>(false);
  const [customDealOpen, setCustomDealOpen] = useState<boolean>(false);
  const [constraintsModified, setConstraintsModified] = useState<boolean>(false);
  const customSnapshotRef = useRef<{
    selectedPresetId: string;
    activeShowcaseDeal: ShowcaseDeal | null;
    north: string;
    south: string;
    oppCards: string;
    trump: TrumpName;
    lead: PlayerName;
    playedCards: string[];
  } | null>(null);

  useEffect(() => {
    consumeSharedImage().then((blob) => {
      if (blob) {
        setSharedImage(blob);
        if (window.innerWidth < 900) {
          setMobileDealSubTab('scan');
          setActiveTab('deal');
        } else {
          setScanOpen(true);
        }
      }
    });
  }, []);

  const workerRef = useRef<Worker | null>(null);
  const requestIdRef = useRef<number>(0);
  const pendingKeyRef = useRef<string>('');
  const maxProbWorkerRef = useRef<Worker | null>(null);
  const maxProbRequestIdRef = useRef<number>(0);
  const pendingMaxProbKeyRef = useRef<string>('');

  const validation = useMemo(
    () => validateDeal(north, south, oppCards),
    [north, south, oppCards],
  );

  const possibleShapes = useMemo(() => {
    if (!validation.valid) return [];
    // Enforce defender show-outs from playedCards so Constraints matches the engine's exact shape count!
    const effMin: [number, number, number, number] = [...eastSuitMin];
    const effMax: [number, number, number, number] = [...eastSuitMax];
    const activePlayed = replayTargetCards ?? playedCards;
    if (activePlayed.length > 0) {
      const sim = simulatePlay(
        validation.north.cards,
        validation.south.cards,
        validation.oppCards,
        trump,
        lead,
        activePlayed,
      );
      const suitIndex = (s: string) => (s === 'S' ? 0 : s === 'H' ? 1 : s === 'D' ? 2 : 3);
      const playedCountE = [0, 0, 0, 0];
      const playedCountW = [0, 0, 0, 0];
      const voidE = [false, false, false, false];
      const voidW = [false, false, false, false];
      const allTricks = [
        ...sim.completedTricks.map((t) => t.plays),
        ...(sim.currentTrick.length > 0 ? [sim.currentTrick] : []),
      ];
      for (const plays of allTricks) {
        if (plays.length === 0) continue;
        const ledIdx = suitIndex(plays[0].card[0]);
        for (const p of plays) {
          const cIdx = suitIndex(p.card[0]);
          if (p.player === 'E') {
            playedCountE[cIdx] += 1;
            if (cIdx !== ledIdx) voidE[ledIdx] = true;
          } else if (p.player === 'W') {
            playedCountW[cIdx] += 1;
            if (cIdx !== ledIdx) voidW[ledIdx] = true;
          }
        }
      }
      for (let i = 0; i < 4; i++) {
        const avail = validation.oppBySuit[SUITS[i]].length;
        if (voidE[i]) {
          effMax[i] = Math.min(effMax[i], playedCountE[i]);
        }
        if (voidW[i]) {
          effMin[i] = Math.max(effMin[i], avail - playedCountW[i]);
        }
      }
    }
    return enumerateAllowedEastShapes(
      validation.handSize,
      validation.oppBySuit,
      pins,
      effMin,
      effMax,
    );
  }, [validation, pins, eastSuitMin, eastSuitMax, playedCards, replayTargetCards, trump, lead]);

  const includedShapes = useMemo(() => {
    const hasExcluded = excludedShapes.length > 0;
    const excludedSet = hasExcluded ? new Set(excludedShapes) : null;
    const hasZeroSplit = Object.values(suitSplitWeights).some((v) => v === 0);
    if (!hasExcluded && !hasZeroSplit) return possibleShapes;
    return possibleShapes.filter((s) => {
      if (excludedSet?.has(s.key)) return false;
      if (hasZeroSplit) {
        for (let i = 0; i < 4; i++) {
          if (suitSplitWeights[`${i}:${s.east[i]}`] === 0) return false;
        }
      }
      return true;
    });
  }, [possibleShapes, excludedShapes, suitSplitWeights]);

  const allowedShapesCount = includedShapes.length;

  const currentRequest = useMemo((): SolveRequest => {
    const validOppSet = new Set(validation.oppCards);
    const pinnedEast: string[] = [];
    const pinnedWest: string[] = [];
    for (const [card, owner] of Object.entries(pins)) {
      if (!validOppSet.has(card)) continue;
      if (owner === 'E') pinnedEast.push(card);
      else if (owner === 'W') pinnedWest.push(card);
    }
    pinnedEast.sort();
    pinnedWest.sort();

    const clampedMin: [number, number, number, number] = [0, 0, 0, 0];
    const clampedMax: [number, number, number, number] = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      const avail = validation.oppBySuit[SUITS[i]].length;
      clampedMin[i] = Math.max(0, Math.min(eastSuitMin[i], avail));
      clampedMax[i] = Math.max(clampedMin[i], Math.min(eastSuitMax[i], avail));
    }

    const solvePlayedCards = replayTargetCards ?? playedCards;
    const req: SolveRequest = {
      north: north.trim(),
      south: south.trim(),
      trump,
      lead,
      pinnedEast,
      pinnedWest,
      eastSuitMin: clampedMin,
      eastSuitMax: clampedMax,
      playedCards: solvePlayedCards,
      includeMoveScores: true,
    };
    if (includedShapes.length < possibleShapes.length) {
      req.allowedEastShapes = includedShapes.map((s) => s.east);
    }
    if (oppCards.trim()) {
      req.oppCards = oppCards.trim();
    }
    return req;
  }, [
    validation,
    pins,
    eastSuitMin,
    eastSuitMax,
    excludedShapes,
    includedShapes,
    possibleShapes.length,
    north,
    south,
    oppCards,
    trump,
    lead,
    playedCards,
    replayTargetCards,
  ]);

  const currentRequestKey = useMemo(() => JSON.stringify(currentRequest), [currentRequest]);

  const createWorker = useCallback(() => {
    const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      if (msg.id !== requestIdRef.current) return;

      if (msg.type === 'progress') {
        setProgress(msg.payload);
      } else if (msg.type === 'result') {
        setIsSolving(false);
        setProgress(null);
        setError(null);
        setResult(msg.payload);
        setResultKey(pendingKeyRef.current);
      } else if (msg.type === 'error') {
        setIsSolving(false);
        setProgress(null);
        setError(msg.error);
      }
    };
    w.onerror = (err) => {
      setIsSolving(false);
      setProgress(null);
      setError(err.message || 'Web Worker encountered an unexpected error.');
    };
    workerRef.current = w;
    return w;
  }, []);

  useEffect(() => {
    return () => {
      workerRef.current?.terminate();
      workerRef.current = null;
      maxProbWorkerRef.current?.terminate();
      maxProbWorkerRef.current = null;
    };
  }, []);

  const getWorker = useCallback(() => {
    return workerRef.current ?? createWorker();
  }, [createWorker]);

  const cancelSolve = useCallback(() => {
    requestIdRef.current += 1;
    if (workerRef.current) {
      workerRef.current.terminate();
      workerRef.current = null;
    }
    setIsSolving(false);
    setProgress(null);
  }, []);

  const dispatchSolve = useCallback(
    (mode: 'solve' | 'step', req: SolveRequest, key: string) => {
      if (!validation.valid) return;
      // Terminate any in-flight solve if a new one supersedes it so the worker responds immediately
      if (isSolving && workerRef.current) {
        workerRef.current.terminate();
        workerRef.current = null;
      }
      const reqId = ++requestIdRef.current;
      pendingKeyRef.current = key;
      setIsSolving(true);
      setProgress(null);
      setError(null);

      if (isNativeRustAvailable()) {
        solveWithNativeRust(req)
          .then((resp) => {
            if (requestIdRef.current !== reqId) return;
            setIsSolving(false);
            setProgress(null);
            if (resp.error) {
              setError(resp.error);
            } else {
              setError(null);
              setResult(resp);
              setResultKey(key);
            }
          })
          .catch((err) => {
            if (requestIdRef.current !== reqId) return;
            setIsSolving(false);
            setProgress(null);
            setError(err instanceof Error ? err.message : String(err));
          });
        return;
      }

      const worker = getWorker();
      const message: WorkerRequest = {
        type: mode,
        id: reqId,
        payload: req,
      };
      worker.postMessage(message);
    },
    [validation.valid, isSolving, getWorker],
  );

  // Auto-solve whenever the deal, constraints, or playedCards change (with a tiny debounce for editing)
  const autoSolveTimerRef = useRef<number | null>(null);
  const lastDispatchedKeyRef = useRef<string | null>(null);

  // Animate opening tricks when a mid-hand showcase deal is selected,
  // pausing at the end of each completed 4-card trick until clicked or key-pressed.
  useEffect(() => {
    if (!replayTargetCards) return;
    if (playedCards.length >= replayTargetCards.length) {
      setReplayPausedAtTrickEnd(false);
      setReplayTargetCards(null);
      return;
    }
    if (replayPausedAtTrickEnd) return;
    const nextLen = playedCards.length + 1;
    const timer = window.setTimeout(() => {
      setPlayedCards(replayTargetCards.slice(0, nextLen));
      if (nextLen % 4 === 0 && nextLen < replayTargetCards.length) {
        setReplayPausedAtTrickEnd(true);
      }
    }, 210);
    return () => window.clearTimeout(timer);
  }, [replayTargetCards, playedCards.length, replayPausedAtTrickEnd]);

  const awaitingOpeningLead =
    validation.valid &&
    !replayTargetCards &&
    playedCards.length === 0 &&
    (lead === 'W' || lead === 'E');

  useEffect(() => {
    if (!validation.valid || allowedShapesCount === 0 || awaitingOpeningLead) {
      if (autoSolveTimerRef.current !== null) {
        window.clearTimeout(autoSolveTimerRef.current);
        autoSolveTimerRef.current = null;
      }
      if (awaitingOpeningLead && isSolving) {
        cancelSolve();
      }
      return;
    }

    if (lastDispatchedKeyRef.current === currentRequestKey) {
      return;
    }

    if (autoSolveTimerRef.current !== null) {
      window.clearTimeout(autoSolveTimerRef.current);
    }

    // Immediate solve when stepping cards or on initial load; short debounce when editing deal/constraints
    const solveCardsCount = (replayTargetCards ?? playedCards).length;
    const delay = lastDispatchedKeyRef.current === null || solveCardsCount > 0 ? 16 : 180;
    autoSolveTimerRef.current = window.setTimeout(() => {
      autoSolveTimerRef.current = null;
      lastDispatchedKeyRef.current = currentRequestKey;
      dispatchSolve(solveCardsCount > 0 ? 'step' : 'solve', currentRequest, currentRequestKey);
    }, delay);

    return () => {
      if (autoSolveTimerRef.current !== null) {
        window.clearTimeout(autoSolveTimerRef.current);
        autoSolveTimerRef.current = null;
      }
    };
  }, [validation.valid, allowedShapesCount, awaitingOpeningLead, isSolving, cancelSolve, currentRequest, currentRequestKey, playedCards.length, replayTargetCards, dispatchSolve]);

  const invalidateAnalysis = useCallback(
    (resetPlay = false) => {
      if (isSolving) {
        cancelSolve();
      }
      setResult(null);
      setResultKey(null);
      setMaxProbResult(null);
      setMaxProbResultKey(null);
      setError(null);
      if (resetPlay) {
        setPlayedCards([]);
      } else {
        setConstraintsModified(true);
      }
      lastDispatchedKeyRef.current = null;
    },
    [isSolving, cancelSolve],
  );

  const handleSelectPreset = (presetId: string) => {
    const preset = PRESET_DEALS.find((p) => p.id === presetId);
    if (!preset) return;
    if (isSolving) cancelSolve();

    setSelectedPresetId(preset.id);
    setNorth(preset.request.north);
    setSouth(preset.request.south);
    setOppCards(preset.request.oppCards ?? '');
    setTrump(preset.request.trump);
    setLead(preset.request.lead);
    setPins(buildPinMap(preset.request.pinnedEast, preset.request.pinnedWest));
    setEastSuitMin([...preset.request.eastSuitMin]);
    setEastSuitMax([...preset.request.eastSuitMax]);
    setExcludedShapes([]);
    setPlayedCards([...(preset.request.playedCards ?? [])]);
    setResult(null);
    setResultKey(null);
    setError(null);
    lastDispatchedKeyRef.current = null;
  };

  const handleApplyScannedDeal = (deal: ScannedDeal) => {
    if (isSolving) cancelSolve();
    setSelectedPresetId('custom');
    setNorth(deal.north);
    setSouth(deal.south);
    setOppCards(deal.oppCards ?? '');
    setTrump(deal.trump);
    setLead(deal.lead);
    setPins(buildPinMap(deal.pinnedEast, deal.pinnedWest));
    setEastSuitMin([0, 0, 0, 0]);
    setEastSuitMax([13, 13, 13, 13]);
    setExcludedShapes([]);
    setPlayedCards(deal.openingLead ? [deal.openingLead] : []);
    setReplayTargetCards(null);
    setReplayPausedAtTrickEnd(false);
    setResult(null);
    setResultKey(null);
    setMaxProbResult(null);
    setMaxProbResultKey(null);
    setError(null);
    if (deal.target !== undefined) {
      setProbTarget(deal.target);
    }
    if (deal.contract || (deal.auction && deal.auction.bids.length > 0)) {
      const targetVal = deal.target ?? probTarget;
      setActiveShowcaseDeal({
        id: `scanned-${Date.now()}`,
        title: deal.contract ? `Scanned Deal — ${deal.contract}` : 'Scanned Deal',
        category: 'Scanned',
        difficulty: 'Custom',
        contract: deal.contract ?? (deal.trump === 'NT' ? 'NT' : deal.trump),
        target: targetVal,
        north: deal.north,
        south: deal.south,
        oppCards: deal.oppCards ?? '',
        trump: deal.trump,
        lead: deal.lead,
        pinnedEast: deal.pinnedEast,
        pinnedWest: deal.pinnedWest,
        allowedEastShapes: null,
        playedCards: deal.openingLead ? [deal.openingLead] : [],
        auction: deal.auction ?? null,
        biddingNote: deal.notes || 'Scanned from image.',
        concept: '',
        attribution: { author: 'Scanned Deal', source: 'Image Scan', url: '' },
        totalLayouts: '0',
        ddWinPct: 0,
        ddDeadPct: 0,
        ddUnknownPct: 0,
        isSureTricks: false,
        elapsedMs: 0,
        bestLine: {
          probPct: 0,
          layouts: '0',
          leads: [],
          clauses: [],
          phoneNarrative: {
            headline: '',
            shortSummary: '',
            plan: '',
            whenItMakes: '',
            watchOut: '',
          },
        },
        altLines: [],
      });
    } else {
      setActiveShowcaseDeal(null);
    }
    setConstraintsModified(false);
    lastDispatchedKeyRef.current = null;
    setScanOpen(false);
    setSharedImage(null);
    setActiveTab('play');
  };

  const handleLoadShowcaseDeal = (deal: ShowcaseDeal) => {
    if (isSolving) cancelSolve();
    const pinMap = buildPinMap(deal.pinnedEast, deal.pinnedWest);
    const v = validateDeal(deal.north, deal.south, deal.oppCards ?? '');
    const defaultMaxBounds: [number, number, number, number] = v.valid
      ? [
          v.oppBySuit.S.length,
          v.oppBySuit.H.length,
          v.oppBySuit.D.length,
          v.oppBySuit.C.length,
        ]
      : [13, 13, 13, 13];
    const minBounds: [number, number, number, number] = deal.eastSuitMin
      ? [...deal.eastSuitMin]
      : [0, 0, 0, 0];
    const maxBounds: [number, number, number, number] = deal.eastSuitMax
      ? [
          Math.min(deal.eastSuitMax[0], defaultMaxBounds[0]),
          Math.min(deal.eastSuitMax[1], defaultMaxBounds[1]),
          Math.min(deal.eastSuitMax[2], defaultMaxBounds[2]),
          Math.min(deal.eastSuitMax[3], defaultMaxBounds[3]),
        ]
      : defaultMaxBounds;
    let nextExcluded: string[] = [];
    if (v.valid && deal.allowedEastShapes && deal.allowedEastShapes.length > 0) {
      const allowedKeys = new Set(deal.allowedEastShapes.map((s) => s.join('-')));
      const allShapes = enumerateAllowedEastShapes(
        v.handSize,
        v.oppBySuit,
        pinMap,
        minBounds,
        maxBounds,
      );
      nextExcluded = allShapes.filter((s) => !allowedKeys.has(s.key)).map((s) => s.key);
    }
    setSelectedPresetId('custom');
    setNorth(deal.north);
    setSouth(deal.south);
    setOppCards(deal.oppCards ?? '');
    setTrump(deal.trump);
    setLead(deal.lead);
    setPins(pinMap);
    setEastSuitMin(minBounds);
    setEastSuitMax(maxBounds);
    setExcludedShapes(nextExcluded);
    setReplayPausedAtTrickEnd(false);
    if (deal.playedCards && deal.playedCards.length > 0) {
      setPlayedCards([]);
      setReplayTargetCards([...deal.playedCards]);
    } else {
      setPlayedCards([]);
      setReplayTargetCards(null);
    }
    setResult(null);
    setResultKey(null);
    setError(null);
    setMaxProbResult(null);
    setMaxProbResultKey(null);
    setMaxProbError(null);
    setProbTarget(deal.target);
    setActiveShowcaseDeal(deal);
    setConstraintsModified(false);
    lastDispatchedKeyRef.current = null;
    setActiveTab('play');
    try {
      const raw = localStorage.getItem('sure_tricks_seen_deals_v1');
      const seen = new Set<string>(raw ? (JSON.parse(raw) as string[]) : []);
      seen.add(deal.id);
      localStorage.setItem('sure_tricks_seen_deals_v1', JSON.stringify(Array.from(seen)));
      localStorage.setItem('sure_tricks_last_deal_v1', deal.id);
    } catch {
      // Ignore storage errors in private browsing
    }
  };

  // Load a deal from URL query params (?n=...&s=...&trump=...&lead=...&target=...) if present;
  // otherwise load a different, ideally unseen showcase deal on each visit.
  const didInitShowcaseRef = useRef(false);
  useEffect(() => {
    if (!didInitShowcaseRef.current) {
      didInitShowcaseRef.current = true;
      try {
        const params = new URLSearchParams(window.location.search);
        const qNorth = params.get('n');
        const qSouth = params.get('s');
        if (qNorth && qSouth) {
          const rawTrump = (params.get('trump') || 'NT').toUpperCase();
          const qTrump: TrumpName =
            rawTrump === 'S' || rawTrump === 'H' || rawTrump === 'D' || rawTrump === 'C' || rawTrump === 'NT'
              ? rawTrump
              : 'NT';
          const rawLead = (params.get('lead') || 'S').toUpperCase();
          const qLead: PlayerName =
            rawLead === 'N' || rawLead === 'E' || rawLead === 'S' || rawLead === 'W'
              ? rawLead
              : 'S';
          const qOpp = params.get('opp') || '';
          const qPlayed = (params.get('played') || '')
            .split(',')
            .map((c) => c.trim().toUpperCase())
            .filter(Boolean);
          const qTarget = Number(params.get('target'));
          const parseBounds = (raw: string | null, fallback: number): [number, number, number, number] => {
            if (!raw) return [fallback, fallback, fallback, fallback];
            const parts = raw.split(',').map((v) => Number(v.trim()));
            if (parts.length === 4 && parts.every((v) => Number.isFinite(v) && v >= 0 && v <= 13)) {
              return [parts[0], parts[1], parts[2], parts[3]];
            }
            return [fallback, fallback, fallback, fallback];
          };
          const qEMin = parseBounds(params.get('eMin'), 0);
          const qEMax = parseBounds(params.get('eMax'), 13);
          const qPinE = (params.get('pe') || '').split(',').map((c) => c.trim().toUpperCase()).filter(Boolean);
          const qPinW = (params.get('pw') || '').split(',').map((c) => c.trim().toUpperCase()).filter(Boolean);

          setActiveShowcaseDeal(null);
          setSelectedPresetId('custom');
          setNorth(qNorth);
          setSouth(qSouth);
          setOppCards(qOpp);
          setTrump(qTrump);
          setLead(qLead);
          setPins(buildPinMap(qPinE, qPinW));
          setEastSuitMin(qEMin);
          setEastSuitMax(qEMax);
          setExcludedShapes([]);
          setShapeWeights({});
          setSuitSplitWeights({});
          setPlayedCards(qPlayed);
          setReplayTargetCards(null);
          setReplayPausedAtTrickEnd(false);
          if (Number.isFinite(qTarget) && qTarget >= 1 && qTarget <= 13) {
            setProbTarget(Math.round(qTarget));
          }
          setActiveTab('play');
          return;
        }
      } catch {
        // Ignore malformed URL params and fall back to showcase deal
      }

      if (SHOWCASE_DEALS.length > 0) {
        let pool = SHOWCASE_DEALS;
        try {
          const raw = localStorage.getItem('sure_tricks_seen_deals_v1');
          const lastId = localStorage.getItem('sure_tricks_last_deal_v1');
          const seen = new Set<string>(raw ? (JSON.parse(raw) as string[]) : []);
          const unseen = SHOWCASE_DEALS.filter((d) => !seen.has(d.id));
          if (unseen.length > 0) {
            pool = unseen;
          } else {
            // All deals seen: reset cycle, excluding the immediately previous deal
            localStorage.removeItem('sure_tricks_seen_deals_v1');
            const notLast = SHOWCASE_DEALS.filter((d) => d.id !== lastId);
            pool = notLast.length > 0 ? notLast : SHOWCASE_DEALS;
          }
        } catch {
          // Fallback to full pool if localStorage unavailable
        }
        const chosen = pool[Math.floor(Math.random() * pool.length)];
        handleLoadShowcaseDeal(chosen);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const activeDealIndex = useMemo(
    () => (activeShowcaseDeal ? SHOWCASE_DEALS.findIndex((d) => d.id === activeShowcaseDeal.id) : -1),
    [activeShowcaseDeal],
  );

  const handlePrevDeal = () => {
    if (SHOWCASE_DEALS.length === 0) return;
    const idx = activeDealIndex <= 0 ? SHOWCASE_DEALS.length - 1 : activeDealIndex - 1;
    handleLoadShowcaseDeal(SHOWCASE_DEALS[idx]);
  };

  const handleNextDeal = () => {
    if (SHOWCASE_DEALS.length === 0) return;
    const idx = activeDealIndex < 0 || activeDealIndex >= SHOWCASE_DEALS.length - 1 ? 0 : activeDealIndex + 1;
    handleLoadShowcaseDeal(SHOWCASE_DEALS[idx]);
  };

  const handleDealFieldChange = (setter: (v: string) => void) => (val: string) => {
    setter(val);
    setSelectedPresetId('custom');
    setActiveShowcaseDeal(null);
    invalidateAnalysis(true);
  };

  const handleCyclePin = (card: string) => {
    setPins((prev) => {
      const cur = prev[card] ?? 'unknown';
      const next: PinOwner = cur === 'unknown' ? 'E' : cur === 'E' ? 'W' : 'unknown';
      const copy = { ...prev };
      if (next === 'unknown') delete copy[card];
      else copy[card] = next;
      return copy;
    });
    invalidateAnalysis();
  };

  const handleClearPins = () => {
    const forcedPins: Record<string, PinOwner> = {};
    for (const t of endPlayState.completedTricks) {
      for (const p of t.plays) {
        if (p.player === 'E' || p.player === 'W') forcedPins[p.card] = p.player;
      }
    }
    for (const p of endPlayState.currentTrick) {
      if (p.player === 'E' || p.player === 'W') forcedPins[p.card] = p.player;
    }
    setPins(forcedPins);
    invalidateAnalysis();
  };

  const handleChangeEastSuitMin = (idx: number, val: number) => {
    setEastSuitMin((prev) => {
      const next: [number, number, number, number] = [...prev];
      next[idx] = val;
      return next;
    });
    setEastSuitMax((prev) => {
      if (prev[idx] >= val) return prev;
      const next: [number, number, number, number] = [...prev];
      next[idx] = val;
      return next;
    });
    invalidateAnalysis();
  };

  const handleChangeEastSuitMax = (idx: number, val: number) => {
    setEastSuitMax((prev) => {
      const next: [number, number, number, number] = [...prev];
      next[idx] = val;
      return next;
    });
    setEastSuitMin((prev) => {
      if (prev[idx] <= val) return prev;
      const next: [number, number, number, number] = [...prev];
      next[idx] = val;
      return next;
    });
    invalidateAnalysis();
  };

  const handleApplyShapePreset = (preset: 'clear' | 'balanced' | 'no-5-0-trump') => {
    if (!validation.valid) return;
    const avail: [number, number, number, number] = [
      validation.oppBySuit.S.length,
      validation.oppBySuit.H.length,
      validation.oppBySuit.D.length,
      validation.oppBySuit.C.length,
    ];

    if (preset === 'clear') {
      setEastSuitMin([0, 0, 0, 0]);
      setEastSuitMax(avail);
      setExcludedShapes([]);
      setShapeWeights({});
      setSuitSplitWeights({});
    } else if (preset === 'balanced') {
      if (validation.handSize === 13) {
        setEastSuitMin([
          Math.min(2, avail[0]),
          Math.min(2, avail[1]),
          Math.min(2, avail[2]),
          Math.min(2, avail[3]),
        ]);
        setEastSuitMax([
          Math.min(5, avail[0]),
          Math.min(5, avail[1]),
          Math.min(5, avail[2]),
          Math.min(5, avail[3]),
        ]);
      } else {
        const nextMin: [number, number, number, number] = [0, 0, 0, 0];
        const nextMax: [number, number, number, number] = [0, 0, 0, 0];
        for (let i = 0; i < 4; i++) {
          nextMin[i] = Math.max(0, Math.floor(avail[i] / 2) - 1);
          nextMax[i] = Math.min(avail[i], Math.ceil(avail[i] / 2) + 1);
        }
        setEastSuitMin(nextMin);
        setEastSuitMax(nextMax);
      }
    } else if (preset === 'no-5-0-trump' && trump !== 'NT') {
      const tIdx = SUITS.indexOf(trump);
      if (tIdx !== -1 && avail[tIdx] >= 5) {
        setEastSuitMin((prev) => {
          const next: [number, number, number, number] = [...prev];
          next[tIdx] = Math.max(next[tIdx], 1);
          return next;
        });
        setEastSuitMax((prev) => {
          const next: [number, number, number, number] = [...prev];
          next[tIdx] = Math.min(next[tIdx], avail[tIdx] - 1);
          return next;
        });
      }
    }
    invalidateAnalysis();
  };

  const handleToggleShape = (key: string) => {
    setExcludedShapes((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key],
    );
    invalidateAnalysis();
  };

  const handleIncludeAllShapes = () => {
    setExcludedShapes([]);
    setSuitSplitWeights((prev) => {
      const next: Record<string, number> = {};
      for (const [k, v] of Object.entries(prev)) {
        if (v !== 0) next[k] = v;
      }
      return next;
    });
    invalidateAnalysis();
  };

  const handleSetShapeWeight = (key: string, weight: number) => {
    setShapeWeights((prev) => {
      const next = { ...prev };
      if (Math.abs(weight - 1) < 1e-6) {
        delete next[key];
      } else {
        next[key] = weight;
      }
      return next;
    });
  };

  const handleResetShapeWeights = () => {
    setShapeWeights({});
    setSuitSplitWeights({});
  };

  const handleCycleSuitSplitWeight = (suitIdx: number, eastLen: number) => {
    const key = `${suitIdx}:${eastLen}`;
    const cur = suitSplitWeights[key] ?? 1;
    // Cycle: 1× -> 3× -> 10× -> 0× (exclude) -> 1×
    const nextVal = cur === 1 ? 3 : cur === 3 ? 10 : cur === 10 ? 0 : 1;
    setSuitSplitWeights((prev) => {
      const next = { ...prev };
      if (nextVal === 1) {
        delete next[key];
      } else {
        next[key] = nextVal;
      }
      return next;
    });
    // Only invalidate solver cache if exclusion (0×) changed
    if (cur === 0 || nextVal === 0) {
      invalidateAnalysis();
    }
  };

  const handleExcludeAllShapes = () => {
    setExcludedShapes(possibleShapes.map((s) => s.key));
    invalidateAnalysis();
  };

  const handlePlayCard = useCallback((card: string) => {
    setPlayedCards((prev) => [...prev, card]);
  }, []);

  const handlePlayBest = () => {
    if (!result || resultKey !== currentRequestKey || !result.bestMove) return;
    handlePlayCard(result.bestMove);
  };

  const defaultStartPlayed = useMemo(() => {
    if (activeShowcaseDeal) return activeShowcaseDeal.playedCards ?? [];
    const activePreset = PRESET_DEALS.find((p) => p.id === selectedPresetId);
    return activePreset?.request.playedCards ?? [];
  }, [activeShowcaseDeal, selectedPresetId]);

  const isAtDealStart =
    playedCards.length === defaultStartPlayed.length &&
    defaultStartPlayed.every((c, i) => playedCards[i] === c);

  const canUndo = !isAtDealStart && playedCards.length > defaultStartPlayed.length;
  const canReset = !isAtDealStart || constraintsModified;

  const handleUndoMove = () => {
    setPlayedCards((prev) => {
      const startsWithDefault =
        defaultStartPlayed.length > 0 &&
        prev.length >= defaultStartPlayed.length &&
        defaultStartPlayed.every((c, i) => prev[i] === c);
      const minLen = startsWithDefault ? defaultStartPlayed.length : 0;
      if (prev.length <= minLen) return prev;
      if (!autoDefense) {
        return prev.slice(0, -1);
      }

      let next = prev.slice(0, -1);
      while (next.length > minLen) {
        const sim = simulatePlay(
          validation.north.cards,
          validation.south.cards,
          validation.oppCards,
          trump,
          lead,
          next,
        );
        if (isDeclarerSide(sim.currentPlayer)) break;
        next = next.slice(0, -1);
      }
      return next;
    });
  };

  const handleResetPlay = () => {
    if (activeShowcaseDeal) {
      // Restore both the deal's initial playedCards AND original constraints/pins cleanly
      handleLoadShowcaseDeal(activeShowcaseDeal);
      return;
    }
    const activePreset = PRESET_DEALS.find((p) => p.id === selectedPresetId);
    const defaultPlayed = activePreset?.request.playedCards ?? [];
    setPlayedCards((prev) => {
      if (
        defaultPlayed.length > 0 &&
        prev.length === defaultPlayed.length &&
        prev.every((c, i) => c === defaultPlayed[i])
      ) {
        return [];
      }
      return [...defaultPlayed];
    });
    setConstraintsModified(false);
  };

  const openCustomDealModal = () => {
    customSnapshotRef.current = {
      selectedPresetId,
      activeShowcaseDeal,
      north,
      south,
      oppCards,
      trump,
      lead,
      playedCards: [...playedCards],
    };
    setCustomDealOpen(true);
  };

  const cancelCustomDealModal = () => {
    const snap = customSnapshotRef.current;
    if (snap) {
      setSelectedPresetId(snap.selectedPresetId);
      setActiveShowcaseDeal(snap.activeShowcaseDeal);
      setNorth(snap.north);
      setSouth(snap.south);
      setOppCards(snap.oppCards);
      setTrump(snap.trump);
      setLead(snap.lead);
      setPlayedCards(snap.playedCards);
      lastDispatchedKeyRef.current = null;
    }
    customSnapshotRef.current = null;
    setCustomDealOpen(false);
  };

  const handleManualSolve = () => {
    lastDispatchedKeyRef.current = currentRequestKey;
    dispatchSolve(playedCards.length > 0 ? 'step' : 'solve', currentRequest, currentRequestKey);
  };

  const resultIsFresh = result !== null && resultKey === currentRequestKey;

  const fallbackPlayState = useMemo(
    () =>
      simulatePlay(
        validation.north.cards,
        validation.south.cards,
        validation.oppCards,
        trump,
        lead,
        playedCards,
      ),
    [validation.north.cards, validation.south.cards, validation.oppCards, trump, lead, playedCards],
  );

  const freshResult = resultIsFresh ? result : null;

  const cancelMaxProb = useCallback(() => {
    if (maxProbWorkerRef.current) {
      maxProbWorkerRef.current.terminate();
      maxProbWorkerRef.current = null;
    }
    maxProbRequestIdRef.current += 1;
    setIsSolvingMaxProb(false);
  }, []);

  const handleSolveMaxProb = useCallback(
    (targetOverride?: number) => {
      if (!validation.valid || allowedShapesCount === 0) return;
      const tgt = Math.max(1, Math.min(validation.handSize, targetOverride ?? probTarget));
      if (tgt !== probTarget) setProbTarget(tgt);
      if (isSolvingMaxProb) cancelMaxProb();

      const key = `${currentRequestKey}::T=${tgt}`;
      const id = ++maxProbRequestIdRef.current;
      pendingMaxProbKeyRef.current = key;
      setIsSolvingMaxProb(true);
      setMaxProbError(null);
      setStreamingMoveProbs(null);
      setStreamingMoveProbsKey(key);

      if (!maxProbWorkerRef.current) {
        const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
        w.onmessage = (event: MessageEvent<WorkerResponse>) => {
          const msg = event.data;
          if (msg.id !== maxProbRequestIdRef.current) return;
          if (msg.type === 'maxProbProgress') {
            setStreamingMoveProbs(msg.payload);
            setStreamingMoveProbsKey(pendingMaxProbKeyRef.current);
          } else if (msg.type === 'maxProbSnapshot') {
            setMaxProbResult(msg.payload);
            setMaxProbResultKey(pendingMaxProbKeyRef.current);
            setStreamingMoveProbs(msg.payload.moveProbs ?? null);
            setStreamingMoveProbsKey(pendingMaxProbKeyRef.current);
            setMaxProbError(null);
          } else if (msg.type === 'maxProbResult') {
            setMaxProbResult(msg.payload);
            setMaxProbResultKey(pendingMaxProbKeyRef.current);
            setStreamingMoveProbs(null);
            setMaxProbError(null);
            setIsSolvingMaxProb(false);
          } else if (msg.type === 'error') {
            setMaxProbError(msg.error);
            setIsSolvingMaxProb(false);
          }
        };
        w.onerror = (err) => {
          setMaxProbError(err.message || 'Max-Prob worker error.');
          setIsSolvingMaxProb(false);
        };
        maxProbWorkerRef.current = w;
      }

      const payload: MaxProbRequest = {
        ...currentRequest,
        target: tgt,
      };
      const message: WorkerRequest = { type: 'maxProb', id, payload };
      maxProbWorkerRef.current.postMessage(message);
    },
    [validation.valid, validation.handSize, allowedShapesCount, probTarget, isSolvingMaxProb, cancelMaxProb, currentRequest, currentRequestKey],
  );

  // Keep probTarget clamped to handSize and reset shape frequency weights when switching deals
  useEffect(() => {
    if (validation.valid && probTarget > validation.handSize) {
      setProbTarget(validation.handSize);
    }
  }, [validation.valid, validation.handSize, probTarget]);

  useEffect(() => {
    setShapeWeights({});
    setSuitSplitWeights({});
  }, [activeDealIndex]);

  const currentMaxProbKey = `${currentRequestKey}::T=${probTarget}`;
  const maxProbIsFresh =
    maxProbResult !== null && maxProbResultKey === currentMaxProbKey;

  // Combine per-shape multipliers and per-suit-split multipliers
  const combinedShapeWeights = useMemo<Record<string, number>>(() => {
    const hasShapeW = Object.keys(shapeWeights).length > 0;
    const hasSplitW = Object.keys(suitSplitWeights).length > 0;
    if (!hasShapeW && !hasSplitW) return {};
    const out: Record<string, number> = {};
    for (const s of possibleShapes) {
      let mult = shapeWeights[s.key] ?? 1;
      for (let i = 0; i < 4; i++) {
        const sw = suitSplitWeights[`${i}:${s.east[i]}`];
        if (sw !== undefined) mult *= sw;
      }
      if (Math.abs(mult - 1) > 1e-6) {
        out[s.key] = mult;
      }
    }
    return out;
  }, [possibleShapes, shapeWeights, suitSplitWeights]);

  // Instant (<0.1ms) exact re-scoring & re-ranking of Best/Alt lines under user shape frequency weights
  const effectiveMaxProbResult = useMemo<MaxProbResponse | null>(() => {
    if (!maxProbResult) return null;
    const weightKeys = Object.keys(combinedShapeWeights);
    if (weightKeys.length === 0 || !maxProbResult.shapeTotals) {
      return maxProbResult;
    }
    const totals = maxProbResult.shapeTotals;
    let totalMass = 0;
    for (const [k, n] of Object.entries(totals)) {
      const mult = combinedShapeWeights[k] ?? 1;
      if (mult > 0) totalMass += n * mult;
    }
    if (totalMass <= 0) return maxProbResult;

    const rescoreLine = (ln: typeof maxProbResult.bestLine) => {
      if (!ln.shapeWins) return ln;
      let winMass = 0;
      for (const [k, w] of Object.entries(ln.shapeWins)) {
        const mult = combinedShapeWeights[k] ?? 1;
        if (mult > 0) winMass += w * mult;
      }
      const probPct = Math.min(100, Math.round((winMass / totalMass) * 10000) / 100);
      return { ...ln, probPct };
    };

    const allLines = [
      rescoreLine(maxProbResult.bestLine),
      ...maxProbResult.altLines.map(rescoreLine),
    ].sort((a, b) => b.probPct - a.probPct);

    const bestLine = allLines[0];
    const altLines = allLines.slice(1);
    const moveProbs: Record<string, number> = {};
    for (const ln of allLines) {
      if (ln.firstMove) {
        moveProbs[ln.firstMove] = Math.max(moveProbs[ln.firstMove] ?? 0, ln.probPct);
      }
    }
    return {
      ...maxProbResult,
      bestProbPct: bestLine.probPct,
      bestMove: bestLine.firstMove,
      bestLine,
      altLines,
      moveProbs,
    };
  }, [maxProbResult, combinedShapeWeights]);
  const freshStreamingMoveProbs =
    streamingMoveProbs !== null && streamingMoveProbsKey === currentMaxProbKey
      ? streamingMoveProbs
      : null;

  // Compute end-of-replay state so both solvers run for the decision point during animation
  const endPlayState = useMemo(
    () =>
      replayTargetCards
        ? simulatePlay(
            validation.north.cards,
            validation.south.cards,
            validation.oppCards,
            trump,
            lead,
            replayTargetCards,
          )
        : fallbackPlayState,
    [
      replayTargetCards,
      validation.north.cards,
      validation.south.cards,
      validation.oppCards,
      trump,
      lead,
      fallbackPlayState,
    ],
  );
  const maxProbActivePlayer: PlayerName =
    freshResult?.currentPlayer ?? endPlayState.currentPlayer;

  // Auto-run safest-line % solver in the background for the decision point (even during intro replay!)
  useEffect(() => {
    if (
      !validation.valid ||
      allowedShapesCount === 0 ||
      awaitingOpeningLead ||
      endPlayState.isComplete ||
      !isDeclarerSide(maxProbActivePlayer)
    ) {
      cancelMaxProb();
      return;
    }
    if (maxProbIsFresh) return;
    const timer = window.setTimeout(() => {
      handleSolveMaxProb(probTarget);
    }, 80);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    currentMaxProbKey,
    validation.valid,
    allowedShapesCount,
    awaitingOpeningLead,
    endPlayState.isComplete,
    maxProbActivePlayer,
    maxProbIsFresh,
  ]);

  const handleSkipReplay = useCallback(() => {
    if (!replayTargetCards) return;
    setReplayPausedAtTrickEnd(false);
    setPlayedCards([...replayTargetCards]);
    setReplayTargetCards(null);
  }, [replayTargetCards]);

  const handleAdvanceReplay = useCallback(() => {
    if (!replayTargetCards || !replayPausedAtTrickEnd) return;
    setReplayPausedAtTrickEnd(false);
    const nextLen = Math.min(replayTargetCards.length, playedCards.length + 1);
    setPlayedCards(replayTargetCards.slice(0, nextLen));
  }, [replayTargetCards, replayPausedAtTrickEnd, playedCards.length]);

  const handlePrevTrickReplay = useCallback(() => {
    if (replayTargetCards) {
      // Step back to the end of the previous completed 4-card trick
      const completed = Math.floor(playedCards.length / 4);
      const isMidTrick = playedCards.length % 4 !== 0;
      const targetTricks = isMidTrick ? completed : Math.max(0, completed - 1);
      const prevLen = targetTricks * 4;
      setPlayedCards(replayTargetCards.slice(0, prevLen));
      setReplayPausedAtTrickEnd(prevLen > 0);
      return;
    }
    // Also allow stepping back one trick from the decision point of a mid-hand showcase deal
    const intro = activeShowcaseDeal?.playedCards;
    if (intro && intro.length >= 4 && playedCards.length === intro.length) {
      const prevLen = Math.max(0, Math.floor((intro.length - 1) / 4) * 4);
      setReplayTargetCards([...intro]);
      setPlayedCards(intro.slice(0, prevLen));
      setReplayPausedAtTrickEnd(prevLen > 0);
    }
  }, [replayTargetCards, playedCards.length, activeShowcaseDeal]);

  // Allow Space / Enter / ArrowRight to advance paused trick replay, ArrowLeft to go back a trick, Escape to skip
  useEffect(() => {
    if (!isReplayingIntro || !replayPausedAtTrickEnd) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === ' ' || e.key === 'Enter' || e.key === 'ArrowRight') {
        e.preventDefault();
        handleAdvanceReplay();
      } else if (e.key === 'ArrowLeft' || e.key === 'Backspace') {
        e.preventDefault();
        handlePrevTrickReplay();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        handleSkipReplay();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isReplayingIntro, replayPausedAtTrickEnd, handleAdvanceReplay, handlePrevTrickReplay, handleSkipReplay]);

  // Close open modals/drawers on Escape
  useEffect(() => {
    if (!customDealOpen && !dealPickerOpen && !aiSettingsOpen) {
      return;
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (aiSettingsOpen) setAiSettingsOpen(false);
      else if (customDealOpen) cancelCustomDealModal();
      else if (dealPickerOpen) setDealPickerOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [customDealOpen, dealPickerOpen, aiSettingsOpen]);

  const handleReplayIntro = useCallback(() => {
    const intro = activeShowcaseDeal?.playedCards;
    if (!intro || intro.length === 0) return;
    if (isSolving) cancelSolve();
    cancelMaxProb();
    setReplayPausedAtTrickEnd(false);
    setPlayedCards([]);
    setReplayTargetCards([...intro]);
  }, [activeShowcaseDeal, isSolving, cancelSolve, cancelMaxProb]);

  return (
    <div className="app-shell">
      {/* Desktop Header (hidden on mobile Play tab for maximum felt space) */}
      <header className="app-header">
        <div className="brand">
          <div className="brand-icon" aria-hidden="true">
            ♠
          </div>
          <div>
            <h1 className="brand-title">
              Sure Tricks
              <span className="brand-badge">
                {isNativeRustAvailable() ? 'Native ARM64' : 'Single-Dummy WASM'}
              </span>
            </h1>
            <p className="brand-subtitle">
              Exact minimax guarantee analyzer over all valid East–West distributions
            </p>
          </div>
        </div>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8, flexShrink: 0 }}>
          {deferredInstallPrompt && !isInstalled && (
            <button
              type="button"
              className="btn"
              onClick={() => void handleInstallClick()}
              style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
              title="Install Sure Tricks as a standalone app"
            >
              <Download size={15} />
              <span>Install App</span>
            </button>
          )}
          {!hasBuiltinAiProxy() && (
            <button
              type="button"
              className="btn"
              onClick={() => setAiSettingsOpen(true)}
              style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
              title="Configure Bring-Your-Own-AI (Gemini, OpenAI, Claude, or local Ollama)"
            >
              <Sparkles size={15} />
              <span>
                {isAiConfigured(aiConfig)
                  ? `AI · ${AI_PROVIDER_PRESETS[aiConfig.provider].shortLabel}`
                  : 'AI Settings'}
              </span>
              {isAiConfigured(aiConfig) && <span className="tweak-active-dot" aria-hidden="true" />}
            </button>
          )}
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => setScanOpen(true)}
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <Camera size={16} />
            <span>Scan Deal</span>
          </button>
        </div>
      </header>

      {/* Slim Dismissible Install Banner (Android/Chrome native 1-tap or iOS Safari Share tip) */}
      {!isInstalled && !installDismissed && (deferredInstallPrompt || showIosInstallHint) && (
        <div className="pwa-install-banner" role="region" aria-label="Install app">
          <div className="pwa-install-text">
            {deferredInstallPrompt ? (
              <span>Install Sure Tricks for full-screen offline play</span>
            ) : (
              <span>
                Install full-screen: tap <Share size={12} style={{ verticalAlign: '-2px' }} />{' '}
                <strong>Share</strong> → <strong>Add to Home Screen</strong>
              </span>
            )}
          </div>
          <div className="pwa-install-actions">
            {deferredInstallPrompt && (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => void handleInstallClick()}
              >
                <Download size={13} />
                <span>Install</span>
              </button>
            )}
            <button
              type="button"
              className="pwa-install-close"
              onClick={handleDismissInstall}
              aria-label="Dismiss install banner"
            >
              <X size={14} />
            </button>
          </div>
        </div>
      )}

      <main className={`workspace-grid tab-${activeTab}`}>
        {/* Primary Column: Interactive Bridge Playing Table */}
        <div className="play-column">
          <PlayExplorer
            selectedPresetId={selectedPresetId}
            onSelectPreset={handleSelectPreset}
            validation={validation}
            trump={trump}
            lead={lead}
            pins={pins}
            eastSuitMin={eastSuitMin}
            eastSuitMax={eastSuitMax}
            playedCards={playedCards}
            awaitingOpeningLead={awaitingOpeningLead}
            isSolving={isSolving}
            progress={progress}
            result={result}
            resultIsFresh={resultIsFresh}
            error={error}
            onSolve={handleManualSolve}
            onCancel={cancelSolve}
            onPlayCard={handlePlayCard}
            onPlayBest={handlePlayBest}
            onUndoMove={handleUndoMove}
            onResetPlay={handleResetPlay}
            canUndo={canUndo}
            canReset={canReset}
            constraintsModified={constraintsModified}
            autoDefense={autoDefense}
            onToggleAutoDefense={() => setAutoDefense((v) => !v)}
            onOpenConstraints={() => setActiveTab('constraints')}
            onCyclePin={handleCyclePin}
            possibleShapes={possibleShapes}
            suitSplitWeights={suitSplitWeights}
            onCycleSuitSplitWeight={handleCycleSuitSplitWeight}
            onResetWeights={handleResetShapeWeights}
            hasCustomWeights={Object.keys(combinedShapeWeights).length > 0}
            probTarget={probTarget}
            onChangeProbTarget={(t) => {
              const clamped = Math.max(1, Math.min(Math.max(1, validation.handSize), t));
              setProbTarget(clamped);
            }}
            isSolvingMaxProb={isSolvingMaxProb}
            maxProbResult={effectiveMaxProbResult}
            maxProbIsFresh={maxProbIsFresh}
            streamingMoveProbs={freshStreamingMoveProbs}
            maxProbError={maxProbError}
            onSolveMaxProb={handleSolveMaxProb}
            onCancelMaxProb={cancelMaxProb}
            activeDeal={activeShowcaseDeal}
            activeDealIndex={activeDealIndex}
            totalDeals={SHOWCASE_DEALS.length}
            onPrevDeal={handlePrevDeal}
            onNextDeal={handleNextDeal}
            onOpenDealPicker={() => {
              if (window.innerWidth < 900) {
                setMobileDealSubTab('examples');
                setActiveTab('deal');
                window.scrollTo(0, 0);
              } else {
                setDealPickerOpen(true);
              }
            }}
            onOpenCustomDeal={openCustomDealModal}
            isReplayingIntro={isReplayingIntro}
            replayPausedAtTrickEnd={replayPausedAtTrickEnd}
            replayTotalCards={replayTargetCards?.length ?? 0}
            onAdvanceReplay={handleAdvanceReplay}
            onPrevTrickReplay={handlePrevTrickReplay}
            onSkipReplay={handleSkipReplay}
            onReplayIntro={
              activeShowcaseDeal?.playedCards && activeShowcaseDeal.playedCards.length > 0
                ? handleReplayIntro
                : undefined
            }
            aiConfig={aiConfig}
            onOpenAiSettings={() => setAiSettingsOpen(true)}
          />
        </div>

        {/* Secondary Column (Constraints Panel on Desktop / Mobile Constraints Tab) */}
        <div className="sidebar-column">
          <div className="sidebar-constraints-wrap">
            <ConstraintsPanel
              validation={validation}
              trump={trump}
              pins={pins}
              onCyclePin={handleCyclePin}
              onClearPins={handleClearPins}
              eastSuitMin={eastSuitMin}
              eastSuitMax={eastSuitMax}
              onChangeEastSuitMin={handleChangeEastSuitMin}
              onChangeEastSuitMax={handleChangeEastSuitMax}
              onApplyShapePreset={handleApplyShapePreset}
              possibleShapes={possibleShapes}
              excludedShapes={excludedShapes}
              shapeWeights={shapeWeights}
              onToggleShape={handleToggleShape}
              onSetShapeWeight={handleSetShapeWeight}
              onResetShapeWeights={handleResetShapeWeights}
              onIncludeAllShapes={handleIncludeAllShapes}
              onExcludeAllShapes={handleExcludeAllShapes}
            />
          </div>
        </div>

        {/* Mobile Full-Screen Deals Tab (< 900px: Examples | Scan | Manual) */}
        <div className="deals-column">
          <div className="mobile-deals-shell">
            <div className="mobile-deals-seg" role="tablist" aria-label="Load a deal">
              <button
                type="button"
                role="tab"
                aria-selected={mobileDealSubTab === 'examples'}
                className={`mobile-deals-seg-btn ${mobileDealSubTab === 'examples' ? 'active' : ''}`}
                onClick={() => setMobileDealSubTab('examples')}
              >
                <BookOpen size={14} />
                <span>Examples</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mobileDealSubTab === 'scan'}
                className={`mobile-deals-seg-btn ${mobileDealSubTab === 'scan' ? 'active' : ''}`}
                onClick={() => setMobileDealSubTab('scan')}
              >
                <Camera size={14} />
                <span>Scan</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mobileDealSubTab === 'manual'}
                className={`mobile-deals-seg-btn ${mobileDealSubTab === 'manual' ? 'active' : ''}`}
                onClick={() => setMobileDealSubTab('manual')}
              >
                <Layers size={14} />
                <span>Manual</span>
              </button>
            </div>

            {mobileDealSubTab === 'examples' && (
              <DealPickerDrawer
                isOpen
                embedded
                activeDealId={activeShowcaseDeal?.id ?? null}
                onSelectDeal={handleLoadShowcaseDeal}
                onClose={() => {
                  setActiveTab('play');
                  window.scrollTo(0, 0);
                }}
              />
            )}

            {mobileDealSubTab === 'scan' && (
              <ScanDealModal
                isOpen
                embedded
                initialImage={sharedImage}
                onClose={() => {
                  setSharedImage(null);
                  setActiveTab('play');
                }}
                onApplyDeal={handleApplyScannedDeal}
              />
            )}

            {mobileDealSubTab === 'manual' && (
              <div className="mobile-manual-wrap">
                <DealEditor
                  selectedPresetId={selectedPresetId}
                  onSelectPreset={(id) => {
                    handleSelectPreset(id);
                    setActiveShowcaseDeal(null);
                    setConstraintsModified(false);
                    setActiveTab('play');
                    window.scrollTo(0, 0);
                  }}
                  north={north}
                  south={south}
                  oppCards={oppCards}
                  trump={trump}
                  lead={lead}
                  onChangeNorth={handleDealFieldChange(setNorth)}
                  onChangeSouth={handleDealFieldChange(setSouth)}
                  onChangeOppCards={handleDealFieldChange(setOppCards)}
                  onChangeTrump={(t) => {
                    setTrump(t);
                    setSelectedPresetId('custom');
                    setActiveShowcaseDeal(null);
                    invalidateAnalysis(true);
                  }}
                  onChangeLead={(l) => {
                    setLead(l);
                    setSelectedPresetId('custom');
                    setActiveShowcaseDeal(null);
                    invalidateAnalysis(true);
                  }}
                  validation={validation}
                />
                <div className="mobile-manual-foot">
                  <button
                    type="button"
                    className="btn btn-primary"
                    style={{ width: '100%' }}
                    disabled={!validation.valid}
                    onClick={() => {
                      if (!validation.valid) return;
                      setActiveTab('play');
                      window.scrollTo(0, 0);
                    }}
                  >
                    Solve This Deal
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </main>

      {/* Mobile Bottom Navigation Bar (< 900px) — 3 peer full-screen tabs */}
      <nav className="mobile-bottom-nav" aria-label="Main navigation">
        <button
          type="button"
          className={`mobile-nav-btn ${activeTab === 'play' ? 'active' : ''}`}
          onClick={() => {
            setActiveTab('play');
            window.scrollTo(0, 0);
          }}
        >
          <Play size={18} />
          <span>Play</span>
        </button>

        <button
          type="button"
          className={`mobile-nav-btn ${activeTab === 'deal' ? 'active' : ''}`}
          onClick={() => {
            setActiveTab('deal');
            window.scrollTo(0, 0);
          }}
        >
          <BookOpen size={18} />
          <span>Deals</span>
        </button>

        <button
          type="button"
          className={`mobile-nav-btn ${activeTab === 'constraints' ? 'active' : ''}`}
          onClick={() => {
            setActiveTab('constraints');
            window.scrollTo(0, 0);
          }}
        >
          <SlidersHorizontal size={18} />
          <span>Opponents</span>
          {validation.valid && (
            <span className="mobile-nav-badge">{allowedShapesCount}</span>
          )}
        </button>
      </nav>

      <DealPickerDrawer
        isOpen={dealPickerOpen}
        activeDealId={activeShowcaseDeal?.id ?? null}
        onSelectDeal={handleLoadShowcaseDeal}
        onClose={() => setDealPickerOpen(false)}
      />

      {customDealOpen && (
        <div
          className="dp-backdrop"
          onClick={cancelCustomDealModal}
          role="dialog"
          aria-modal="true"
          aria-label="Load Custom Deal"
        >
          <div className="dp-drawer" onClick={(e) => e.stopPropagation()}>
            <div className="dp-header">
              <div className="dp-title">
                <Layers size={17} />
                <h3>Load Custom Deal</h3>
              </div>
              <button
                type="button"
                className="dp-close-btn"
                onClick={cancelCustomDealModal}
                aria-label="Cancel and close"
              >
                <X size={18} />
              </button>
            </div>
            <div style={{ overflowY: 'auto', flex: 1 }}>
              <DealEditor
                selectedPresetId={selectedPresetId}
                onSelectPreset={(id) => {
                  handleSelectPreset(id);
                  setActiveShowcaseDeal(null);
                  setConstraintsModified(false);
                  customSnapshotRef.current = null;
                  setCustomDealOpen(false);
                }}
                north={north}
                south={south}
                oppCards={oppCards}
                trump={trump}
                lead={lead}
                onChangeNorth={handleDealFieldChange(setNorth)}
                onChangeSouth={handleDealFieldChange(setSouth)}
                onChangeOppCards={handleDealFieldChange(setOppCards)}
                onChangeTrump={(t) => {
                  setTrump(t);
                  setSelectedPresetId('custom');
                  setActiveShowcaseDeal(null);
                  invalidateAnalysis(true);
                }}
                onChangeLead={(l) => {
                  setLead(l);
                  setSelectedPresetId('custom');
                  setActiveShowcaseDeal(null);
                  invalidateAnalysis(true);
                }}
                validation={validation}
              />
            </div>
            <div className="dp-footer-actions">
              <button type="button" className="btn" onClick={cancelCustomDealModal}>
                Cancel
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={!validation.valid}
                onClick={() => {
                  if (!validation.valid) return;
                  customSnapshotRef.current = null;
                  setCustomDealOpen(false);
                }}
              >
                Apply Deal
              </button>
            </div>
          </div>
        </div>
      )}

      <ScanDealModal
        isOpen={scanOpen}
        initialImage={sharedImage}
        onClose={() => {
          setScanOpen(false);
          setSharedImage(null);
        }}
        onApplyDeal={handleApplyScannedDeal}
      />

      <AiSettingsModal
        isOpen={aiSettingsOpen}
        config={aiConfig}
        onSave={setAiConfig}
        onClose={() => setAiSettingsOpen(false)}
      />
    </div>
  );
};

export default App;
