<script>
  let { payload, showExcerpt = $bindable(false) } = $props();
</script>

<div class="ctx">
  <div class="main">
    <p class="clip"><span>Corte</span> {payload.clip_title || "sem título"}</p>
    <blockquote class="comment">{payload.comment}</blockquote>
  </div>
  {#if payload.excerpt}
    <aside class="excerpt" class:open={showExcerpt}>
      <button class="toggle" onclick={() => (showExcerpt = !showExcerpt)} aria-expanded={showExcerpt}>
        {showExcerpt ? "Esconder trecho" : "Ver trecho do corte"}
      </button>
      <p>{payload.excerpt}</p>
    </aside>
  {/if}
</div>

<style>
  .ctx {
    display: grid;
    grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr);
    gap: 28px;
    align-items: start;
  }
  .clip {
    margin: 0 0 8px;
    color: var(--ink-2);
    font-size: var(--step--1);
  }
  .clip span {
    font-weight: 700;
    color: var(--ink-3);
    margin-right: 4px;
  }
  .comment {
    margin: 0;
    font-size: var(--step-3);
    line-height: 1.3;
    font-weight: 600;
    letter-spacing: -0.01em;
    max-width: 32ch;
    overflow-wrap: anywhere;
    white-space: pre-line;
  }
  .excerpt {
    font-size: var(--step--1);
    color: var(--ink-2);
    border-left: 2px solid var(--line);
    padding-left: 14px;
    max-height: 13.5em;
    overflow-y: auto;
  }
  .excerpt p {
    margin: 0;
    line-height: 1.55;
  }
  .toggle {
    display: none;
  }
  @media (max-width: 760px) {
    .ctx {
      grid-template-columns: 1fr;
      gap: 10px;
    }
    .comment {
      font-size: var(--step-2);
    }
    .toggle {
      display: inline-block;
      background: none;
      border: 0;
      padding: 0;
      color: var(--ink-2);
      text-decoration: underline;
      text-underline-offset: 3px;
      font-size: var(--step--1);
      font-weight: 600;
    }
    .excerpt {
      border-left: 0;
      padding-left: 0;
      max-height: none;
    }
    .excerpt p {
      display: none;
      margin-top: 6px;
    }
    .excerpt.open p {
      display: block;
    }
  }
</style>
