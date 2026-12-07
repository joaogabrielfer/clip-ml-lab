<script>
  let { payload, showExcerpt = $bindable(false) } = $props();
</script>

<div class="ctx">
  <div class="row">
    <p class="clip"><span>Corte</span> {payload.clip_title || "sem título"}</p>
    {#if payload.excerpt}
      <button class="toggle" onclick={() => (showExcerpt = !showExcerpt)} aria-expanded={showExcerpt}>
        <span>{showExcerpt ? "Esconder trecho" : "Ver trecho"}</span>
        <span class="chev" aria-hidden="true">{showExcerpt ? "▴" : "▾"}</span>
        <kbd>T</kbd>
      </button>
    {/if}
  </div>
  {#if payload.excerpt && showExcerpt}
    <p class="excerpt">{payload.excerpt}</p>
  {/if}
</div>

<style>
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px 14px;
  }
  .clip {
    margin: 0;
    color: var(--ink-2);
    font-size: var(--step--1);
  }
  .clip span {
    font-weight: 700;
    color: var(--ink-3);
    margin-right: 4px;
  }
  .toggle {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 5px 11px;
    min-height: 34px;
    color: var(--ink-2);
    font-size: var(--step--1);
    font-weight: 650;
  }
  .toggle:hover {
    color: var(--ink);
    border-color: var(--ink-3);
  }
  .chev {
    font-size: 0.8em;
    opacity: 0.75;
  }
  .excerpt {
    font-size: var(--step--1);
    color: var(--ink-2);
    max-width: 70ch;
    margin: 8px 0 0;
    padding: 10px 12px;
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    line-height: 1.5;
  }
</style>
