<script>
  import { onMount } from "svelte";

  // "Nenhuma presta": why? Tags + free text feed the next Prism Reply batch (scripts/judge_feedback.py).
  let { reasons = [], item = null, leftSide = "a", rightSide = "b", onSave, onRewrite = null, onCancel } = $props();
  let picked = $state([]);
  let note = $state("");
  let sheet;

  const textA = $derived(item?.payload?.sides?.[leftSide]?.text || "");
  const textB = $derived(item?.payload?.sides?.[rightSide]?.text || "");

  function toggle(id) {
    picked = picked.includes(id) ? picked.filter((x) => x !== id) : [...picked, id];
  }
  function save() {
    onSave(picked, note.trim());
  }
  function onKey(e) {
    if (e.key === "Escape") {
      e.preventDefault();
      return onCancel();
    }
    const inText = e.target instanceof HTMLTextAreaElement;
    if (!inText && e.key.toLowerCase() === "e" && onRewrite) {
      e.preventDefault();
      return onRewrite();
    }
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
  <p class="sub">Os próximos rascunhos do Prism Reply evitam esses problemas. Marque rápido ou salve direto.</p>

  {#if textA || textB}
    <div class="ref-strip">
      {#if textA}<p><strong class="ta">A</strong> {textA}</p>{/if}
      {#if textB && !item?.shown_side}<p><strong class="tb">B</strong> {textB}</p>{/if}
    </div>
  {/if}

  <div class="tags" role="group" aria-label="Motivos">
    {#each reasons as r, i}
      <button type="button" class:on={picked.includes(r.id)} aria-pressed={picked.includes(r.id)} onclick={() => toggle(r.id)}>
        {r.label} <kbd>{i + 1}</kbd>
      </button>
    {/each}
  </div>
  <label for="why-note">Nota opcional</label>
  <textarea id="why-note" rows="2" maxlength="300" bind:value={note} placeholder="ex.: não pegou a ironia do comentário"></textarea>
  <div class="row">
    {#if onRewrite}
      <button type="button" class="rewrite" onclick={onRewrite}>Prefiro reescrever <kbd>E</kbd></button>
    {/if}
    <button type="button" class="cancel" onclick={onCancel}>Cancelar <kbd>Esc</kbd></button>
    <button type="button" class="save" onclick={save}>Salvar <kbd>↵</kbd></button>
  </div>
</div>

<style>
  .scrim {
    position: fixed;
    inset: 0;
    background: color-mix(in srgb, var(--ink) 38%, transparent);
    z-index: 50;
  }
  .sheet {
    position: fixed;
    z-index: 51;
    left: 50%;
    top: 10vh;
    transform: translateX(-50%);
    width: min(640px, calc(100vw - 32px));
    max-height: 86vh;
    overflow-y: auto;
    background: var(--paper);
    border-radius: var(--r-lens);
    padding: 20px 22px 18px;
    border: 1px solid var(--line);
    box-shadow: var(--shadow-sheet);
    outline: none;
  }
  h2 {
    margin: 0;
    font-size: var(--step-2);
  }
  .sub {
    margin: 3px 0 12px;
    color: var(--ink-2);
    font-size: var(--step--1);
  }
  .ref-strip {
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    padding: 8px 11px;
    margin-bottom: 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: var(--step--1);
    color: var(--ink-2);
  }
  .ref-strip p {
    margin: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .ta {
    color: var(--a);
    margin-right: 6px;
  }
  .tb {
    color: var(--b);
    margin-right: 6px;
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
    font-weight: 650;
    font-size: var(--step--1);
    display: inline-flex;
    gap: 8px;
    align-items: center;
    transition: background-color 0.1s ease, color 0.1s ease;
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
    margin: 14px 0 5px;
  }
  textarea {
    width: 100%;
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    background: var(--paper-2);
    padding: 10px 12px;
    font-size: var(--step-0);
    resize: vertical;
  }
  .row {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
    margin-top: 14px;
    flex-wrap: wrap;
  }
  .row button {
    border-radius: var(--r-ctl);
    padding: 10px 15px;
    font-weight: 700;
    display: inline-flex;
    gap: 8px;
    align-items: center;
  }
  .rewrite {
    margin-right: auto;
    background: var(--ok-soft);
    color: var(--ok);
    border: 1px solid color-mix(in srgb, var(--ok) 45%, transparent);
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
    }
    .tags button {
      padding: 9px 12px;
    }
    .rewrite {
      width: 100%;
      margin-right: 0;
      justify-content: center;
    }
    .cancel,
    .save {
      flex: 1;
      justify-content: center;
      min-height: 48px;
    }
  }
</style>
