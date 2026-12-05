<script>
  import { onMount } from "svelte";

  // "Nenhuma presta": why? Tags + free text feed the next Prism Reply batch (scripts/judge_feedback.py).
  let { reasons = [], onSave, onCancel } = $props();
  let picked = $state([]);
  let note = $state("");
  let sheet;

  function toggle(id) {
    picked = picked.includes(id) ? picked.filter((x) => x !== id) : [...picked, id];
  }
  function save() {
    onSave(picked, note.trim());
  }
  function onKey(e) {
    if (e.key === "Escape") return onCancel();
    const inText = e.target instanceof HTMLTextAreaElement;
    if (e.key === "Enter" && (!inText || e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      return save();
    }
    if (!inText && /^[1-9]$/.test(e.key) && reasons[+e.key - 1]) {
      e.preventDefault();
      toggle(reasons[+e.key - 1].id);
    }
  }
  onMount(() => sheet?.focus());
</script>

<div class="scrim" onclick={onCancel} aria-hidden="true"></div>
<div class="sheet" role="dialog" aria-modal="true" aria-labelledby="why-title" onkeydown={onKey} tabindex="-1" bind:this={sheet}>
  <h2 id="why-title">Por que nenhuma presta?</h2>
  <p class="sub">Os próximos rascunhos do Prism Reply passam a evitar isso. Pode marcar vários, escrever, ou só salvar.</p>
  <div class="tags" role="group" aria-label="Motivos">
    {#each reasons as r, i}
      <button class:on={picked.includes(r.id)} aria-pressed={picked.includes(r.id)} onclick={() => toggle(r.id)}>
        {r.label} <kbd>{i + 1}</kbd>
      </button>
    {/each}
  </div>
  <label for="why-note">Em suas palavras</label>
  <textarea id="why-note" rows="3" maxlength="300" bind:value={note} placeholder="ex.: as duas explicam o vídeo em vez de perguntar algo pra pessoa"></textarea>
  <div class="row">
    <button class="cancel" onclick={onCancel}>Cancelar <kbd>Esc</kbd></button>
    <button class="save" onclick={save}>Salvar motivo <kbd>↵</kbd></button>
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
    margin: 2px 0 14px;
    color: var(--ink-2);
    font-size: var(--step--1);
  }
  .tags {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .tags button {
    border: 1px solid var(--line);
    background: var(--paper-2);
    border-radius: 999px;
    padding: 8px 12px;
    font-weight: 600;
    display: inline-flex;
    gap: 8px;
    align-items: center;
  }
  .tags button.on {
    background: var(--ink);
    color: var(--paper);
    border-color: var(--ink);
  }
  label {
    display: block;
    font-weight: 650;
    font-size: var(--step--1);
    margin: 16px 0 5px;
  }
  textarea {
    width: 100%;
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    background: var(--paper-2);
    padding: 12px;
    font-size: var(--step-0);
    resize: vertical;
  }
  .row {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
    margin-top: 14px;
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
  @media (max-width: 760px) {
    .sheet {
      top: auto;
      bottom: 0;
      border-radius: var(--r-lens) var(--r-lens) 0 0;
      width: 100vw;
      padding-bottom: calc(18px + env(safe-area-inset-bottom));
      max-height: 92vh;
      overflow-y: auto;
    }
    .tags button {
      padding: 10px 13px;
    }
    .row button {
      flex: 1;
      justify-content: center;
      min-height: 50px;
    }
  }
</style>
