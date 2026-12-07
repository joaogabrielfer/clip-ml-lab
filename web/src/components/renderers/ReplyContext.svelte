<script>
  let { payload, showExcerpt = $bindable(false) } = $props();

  const catLabels = {
    provocation: "provocação",
    side_taking_debate: "debate",
    criticism: "crítica",
    question: "dúvida",
    humor: "humor",
    praise: "elogio",
    opinion: "opinião",
  };
  const catLabel = $derived(catLabels[payload?.category] || "");
</script>

<div class="ctx">
  <div class="main">
    <div class="meta">
      <p class="clip"><span>Corte</span> {payload.clip_title || "sem título"}</p>
      {#if catLabel}<span class="cat">{catLabel}</span>{/if}
    </div>
    <blockquote class="comment">{payload.comment}</blockquote>
  </div>
  {#if payload.excerpt}
    <aside class="excerpt" class:open={showExcerpt}>
      <button class="toggle" onclick={() => (showExcerpt = !showExcerpt)} aria-expanded={showExcerpt}>
        <span>{showExcerpt ? "Esconder trecho" : "Trecho do corte"}</span>
        <span class="chev" aria-hidden="true">{showExcerpt ? "▴" : "▾"}</span>
        <kbd>T</kbd>
      </button>
      <p>{payload.excerpt}</p>
    </aside>
  {/if}
</div>

<style>
  .ctx {
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr);
    gap: 24px;
    align-items: start;
  }
  .meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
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
  .cat {
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--ink-2);
    background: var(--paper-3);
    padding: 2px 8px;
    border-radius: 999px;
  }
  .comment {
    margin: 0;
    font-size: var(--step-3);
    line-height: 1.28;
    font-weight: 650;
    letter-spacing: -0.01em;
    max-width: 34ch;
    overflow-wrap: anywhere;
    white-space: pre-line;
  }
  .excerpt {
    font-size: var(--step--1);
    color: var(--ink-2);
    border-left: 2px solid var(--line);
    padding-left: 14px;
    max-height: 11.5em;
    overflow-y: auto;
  }
  .excerpt p {
    margin: 0;
    line-height: 1.5;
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
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--paper-2);
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 7px 12px;
      min-height: 38px;
      color: var(--ink-2);
      font-size: var(--step--1);
      font-weight: 650;
    }
    .chev {
      font-size: 0.8em;
      opacity: 0.75;
    }
    .excerpt {
      border-left: 0;
      padding-left: 0;
      max-height: none;
    }
    .excerpt p {
      display: none;
      margin-top: 8px;
      padding: 10px 12px;
      background: var(--paper-2);
      border: 1px solid var(--line);
      border-radius: var(--r-ctl);
    }
    .excerpt.open p {
      display: block;
    }
  }
</style>
