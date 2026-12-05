<script>
  let { payload, showExcerpt = $bindable(false) } = $props();
</script>

<div class="ctx">
  <p class="clip"><span>Corte</span> {payload.clip_title || "sem título"}</p>
  {#if payload.excerpt}
    <button class="toggle" onclick={() => (showExcerpt = !showExcerpt)} aria-expanded={showExcerpt}>
      {showExcerpt ? "Esconder trecho" : "Ver trecho do corte"}
    </button>
    {#if showExcerpt}<p class="excerpt">{payload.excerpt}</p>{/if}
  {/if}
</div>

<style>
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
    background: none;
    border: 0;
    padding: 0;
    margin-top: 4px;
    color: var(--ink-2);
    text-decoration: underline;
    text-underline-offset: 3px;
    font-size: var(--step--1);
    font-weight: 600;
  }
  .excerpt {
    font-size: var(--step--1);
    color: var(--ink-2);
    max-width: 70ch;
    margin: 6px 0 0;
  }
</style>
