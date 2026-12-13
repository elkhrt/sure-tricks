import React, { useEffect, useState } from 'react';
import { Eye, EyeOff, KeyRound, ShieldCheck, Sparkles, Trash2, X } from 'lucide-react';
import {
  AI_PROVIDER_PRESETS,
  type AiConfig,
  type AiProvider,
  clearAiKey,
  hasBuiltinAiProxy,
  isAiConfigured,
  saveAiConfig,
} from '../llmNarrator';

export interface AiSettingsModalProps {
  isOpen: boolean;
  config: AiConfig;
  onSave: (next: AiConfig) => void;
  onClose: () => void;
}

const PROVIDER_ORDER: AiProvider[] = ['gemini', 'openai', 'anthropic', 'custom'];

export const AiSettingsModal: React.FC<AiSettingsModalProps> = ({
  isOpen,
  config,
  onSave,
  onClose,
}) => {
  const [draft, setDraft] = useState<AiConfig>(config);
  const [showKey, setShowKey] = useState<boolean>(false);

  useEffect(() => {
    if (isOpen) {
      setDraft(config);
      setShowKey(false);
    }
  }, [isOpen, config]);

  if (!isOpen) return null;

  const preset = AI_PROVIDER_PRESETS[draft.provider];
  const canSave = isAiConfigured(draft) || (!draft.apiKey.trim() && draft.provider !== 'custom');

  const handleSelectProvider = (provider: AiProvider) => {
    const nextPreset = AI_PROVIDER_PRESETS[provider];
    setDraft((prev) => ({
      ...prev,
      provider,
      model: nextPreset.defaultModel,
      baseUrl: provider === 'custom' ? prev.baseUrl || 'http://localhost:11434/v1' : prev.baseUrl,
    }));
  };

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    const next: AiConfig = {
      ...draft,
      apiKey: draft.apiKey.trim(),
      model: draft.model.trim() || preset.defaultModel,
      baseUrl: draft.baseUrl?.trim() || '',
    };
    saveAiConfig(next);
    onSave(next);
    onClose();
  };

  const handleClear = () => {
    const cleared = clearAiKey();
    setDraft(cleared);
    onSave(cleared);
  };

  return (
    <div
      className="dp-backdrop"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Bring Your Own AI Settings"
    >
      <form
        className="dp-drawer ai-settings-modal"
        onClick={(e) => e.stopPropagation()}
        onSubmit={handleSave}
      >
        <div className="dp-header">
          <div className="dp-title">
            <Sparkles size={17} />
            <h3>Bring Your Own AI</h3>
          </div>
          <button
            type="button"
            className="dp-close-btn"
            onClick={onClose}
            aria-label="Close AI settings"
          >
            <X size={18} />
          </button>
        </div>

        <div className="ai-settings-body">
          <p className="ai-settings-intro">
            {hasBuiltinAiProxy()
              ? 'Built-in AI is already active (free rate-limited quota) — no API key needed. Only add your own key below if you want unlimited use or a different model.'
              : 'The exact bridge solver runs 100% locally in WebAssembly with no AI needed. Add your own API key to generate natural-language line explanations for mid-hand and custom deals.'}
          </p>

          <div className="ai-field">
            <label className="ai-label">Provider</label>
            <div className="ai-provider-grid" role="radiogroup" aria-label="AI Provider">
              {PROVIDER_ORDER.map((pid) => {
                const p = AI_PROVIDER_PRESETS[pid];
                const active = draft.provider === pid;
                return (
                  <button
                    key={pid}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    className={`ai-provider-btn ${active ? 'is-active' : ''}`}
                    onClick={() => handleSelectProvider(pid)}
                  >
                    {p.shortLabel}
                  </button>
                );
              })}
            </div>
          </div>

          {draft.provider === 'custom' && (
            <div className="ai-field">
              <label className="ai-label" htmlFor="ai-base-url">
                Base URL (OpenAI-compatible)
              </label>
              <input
                id="ai-base-url"
                type="url"
                className="sc-ai-input ai-input-full"
                placeholder="https://openrouter.ai/api/v1 or http://localhost:11434/v1"
                value={draft.baseUrl ?? ''}
                onChange={(e) => setDraft((prev) => ({ ...prev, baseUrl: e.target.value }))}
              />
            </div>
          )}

          <div className="ai-field">
            <div className="ai-label-row">
              <label className="ai-label" htmlFor="ai-api-key">
                <KeyRound size={12} />
                <span>API Key{preset.requiresKey ? '' : ' (optional)'}</span>
              </label>
              {preset.keyHelpUrl && (
                <a
                  href={preset.keyHelpUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="ai-help-link"
                >
                  {preset.keyHelpLabel} ↗
                </a>
              )}
            </div>
            <div className="ai-key-input-wrap">
              <input
                id="ai-api-key"
                type={showKey ? 'text' : 'password'}
                className="sc-ai-input ai-input-full"
                autoComplete="off"
                spellCheck={false}
                placeholder={preset.keyPlaceholder}
                value={draft.apiKey}
                onChange={(e) => setDraft((prev) => ({ ...prev, apiKey: e.target.value }))}
              />
              <button
                type="button"
                className="ai-eye-btn"
                onClick={() => setShowKey((v) => !v)}
                aria-label={showKey ? 'Hide API key' : 'Show API key'}
              >
                {showKey ? <EyeOff size={14} /> : <Eye size={14} />}
              </button>
            </div>
          </div>

          <div className="ai-field">
            <label className="ai-label" htmlFor="ai-model">
              Model
            </label>
            <input
              id="ai-model"
              type="text"
              className="sc-ai-input ai-input-full"
              value={draft.model}
              onChange={(e) => setDraft((prev) => ({ ...prev, model: e.target.value }))}
              placeholder={preset.defaultModel}
            />
            {preset.models.length > 0 && (
              <div className="ai-model-chips">
                {preset.models.map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`ai-model-chip ${draft.model === m ? 'is-active' : ''}`}
                    onClick={() => setDraft((prev) => ({ ...prev, model: m }))}
                  >
                    {m}
                  </button>
                ))}
              </div>
            )}
          </div>

          <label className="ai-toggle-row">
            <input
              type="checkbox"
              checked={draft.autoExplain}
              onChange={(e) => setDraft((prev) => ({ ...prev, autoExplain: e.target.checked }))}
            />
            <span>
              <strong>Auto-explain mid-hand &amp; custom positions</strong>
              <small>
                Automatically summarizes fresh live solver lines after each play (cached in memory
                so undoing never re-bills).
              </small>
            </span>
          </label>

          <div className="ai-privacy-note">
            <ShieldCheck size={14} />
            <span>
              Stored only in this browser&apos;s <code>localStorage</code> and sent directly from
              your device to {preset.label}. No Sure Tricks backend sees your key.
            </span>
          </div>
        </div>

        <div className="dp-footer-actions ai-footer-actions">
          {config.apiKey && (
            <button
              type="button"
              className="btn ai-clear-btn"
              onClick={handleClear}
              title="Remove saved API key from this browser"
            >
              <Trash2 size={13} />
              <span>Clear Key</span>
            </button>
          )}
          <div style={{ flex: 1 }} />
          <button type="button" className="btn" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="btn btn-primary" disabled={!canSave}>
            Save
          </button>
        </div>
      </form>
    </div>
  );
};
