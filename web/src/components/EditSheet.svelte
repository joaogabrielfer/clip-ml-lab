<script>
  import { onMount, untrack } from "svelte";
  import { api } from "../lib/api.js";

  // Owner rewrites the reply -> stored as a gold SFT example (Prism Reply gates are shown, never blocking).
  let { item, leftSide, rightSide, onSave, onCancel } = $props();

  // Snapshot on open: the sheet is mounted fresh for each edit.
  const init = untrack(() => ({ single: !!item.shown_side, side: item.shown_side || leftSide, sides: item.payload.sides || {} }));
  const single = init.single; // single-rating format shows one reply only
  let base = $state(init.side);
  let text = $state(init.sides[init.side]?.text || "");
  let gate = $state(null);
  let area;

  const n = $derived(text.trim().length);
  const lengthOk = $derived(n >= 20 && n <= 140);

  function from(side) {
    base = side;
    text = side ? item.payload.sides?.[side]?.text || "" : "";
    area?.focus();
  }

  let timer;
  $effect(() => {
    const t = text;
    const b = base;
    clearTimeout(timer);
    if (t.trim().length < 5) {
      gate = null;
      return;
    }
    timer = setTimeout(async () => {
      try {
        gate = await api.checkReply(item.item_id, t, b);
      } catch {
        gate = null;
      }
    }, 450);
  });

  function onKey(e) {
    if (e.key === "Escape") onCancel();
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && n > 0) onSave(text.trim(), base);
  }

  onMount(() => {
    area?.focus();
    area?.setSelectionRange(text.length, text.length);
  });
</script>

<div class="scrim" onclick={onCancel} aria-hidden="true"></div>
<div class="sheet" role="dialog" aria-modal="true" aria-labelledby="edit-title" onkeydown={onKey} tabindex="-1">
  <h2 id="edit-title">Reescrever a resposta</h2>
  <p class="sub">Vira um exemplo ouro para treinar o Prism Reply. Nada é postado.</p>
  <p class="comment">“{item.payload.comment}”</p>

  {#if !single}
    <div class="from" role="group" aria-label="Começar a partir de">
      <button class:on={base === leftSide} onclick={() => from(leftSide)}>Partir de A</button>
      <button class:on={base === rightSide} onclick={() => from(rightSide)}>Partir de B</button>
      <button class:on={!base} onclick={() => from(null)}>Em branco</button>
    </div>
  {/if}

  <label class="visually-hidden" for="edit-text">Sua resposta</label>
  <textarea id="edit-text" bind:this={area} bind:value={text} rows="3" maxlength="400"></textarea>

  <div class="meta">
    <span class:bad={!lengthOk}>{n} caracteres (20 a 140)</span>
    {#if gate && gate.passed === true}
      <span class="okay">Passa nos filtros do Prism Reply</span>
    {:else if gate && gate.passed === false}
      <span class="warn">Filtros marcaram: {gate.reasons.join(", ")}</span>
    {/if}
  </div>

  <div class="row">
    <button class="cancel" onclick={onCancel}>Cancelar <kbd>Esc</kbd></button>
    <button class="save" disabled={!n} onclick={() => onSave(text.trim(), base)}>Salvar reescrita <kbd>Ctrl ↵</kbd></button>
  </div>
</div>

<style>
  .scrim {
    position: fixed;
    inset: 0;
    background: color-mix(in srgb, var(--ink) 35%, transparent);
    z-index: 50;
  }
  .sheet {
    position: fixed;
    z-index: 51;
    left: 50%;
    top: 12vh;
    transform: translateX(-50%);
    width: min(640px, calc(100vw - 32px));
    background: var(--paper);
    border-radius: var(--r-lens);
    padding: 22px 22px 18px;
    border: 1px solid var(--line);
    outline: none;
  }
  h2 {
    margin: 0;
    font-size: var(--step-2);
  }
  .sub {
    margin: 2px 0 12px;
    color: var(--ink-2);
    font-size: var(--step--1);
  }
  .comment {
    margin: 0 0 12px;
    font-weight: 600;
  }
  .from {
    display: flex;
    gap: 6px;
    margin-bottom: 8px;
    flex-wrap: wrap;
  }
  .from button {
    border: 1px solid var(--line);
    background: transparent;
    border-radius: 999px;
    padding: 5px 12px;
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-2);
  }
  .from button.on {
    border-color: var(--ink);
    color: var(--ink);
  }
  textarea {
    width: 100%;
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    background: var(--paper-2);
    padding: 12px;
    font-size: var(--step-1);
    line-height: 1.4;
    resize: vertical;
  }
  .meta {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    font-size: var(--step--1);
    color: var(--ink-2);
    margin: 8px 0 14px;
  }
  .bad {
    color: var(--warn);
  }
  .okay {
    color: var(--ok);
  }
  .warn {
    color: var(--warn);
  }
  .row {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
  }
  .row button {
    border-radius: var(--r-ctl);
    padding: 10px 16px;
    font-weight: 700;
    display: inline-flex;
    gap: 8px;
    align-items: center;
  }
  .cancel {
    background: transparent;
    border: 1px solid var(--line);
  }
  .save {
    background: var(--ink);
    color: var(--paper);
    border: 1px solid var(--ink);
  }
  .save:disabled {
    opacity: 0.4;
  }
  @media (max-width: 760px) {
    .sheet {
      top: auto;
      bottom: 0;
      border-radius: var(--r-lens) var(--r-lens) 0 0;
      width: 100vw;
      padding-bottom: calc(18px + env(safe-area-inset-bottom));
    }
    .row button {
      flex: 1;
      justify-content: center;
      min-height: 50px;
    }
  }
</style>
