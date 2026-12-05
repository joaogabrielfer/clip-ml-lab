<script>
  let { payload, hint = "" } = $props();
  const hintLabel = { yes: "Sim", no: "Não", maybe: "Talvez" };
</script>

<article class="card {hint}">
  <blockquote>{payload.comment}</blockquote>
  {#if hint}<span class="stamp">{hintLabel[hint]}</span>{/if}
  <p class="swipe-help" aria-hidden="true">Arraste para a direita: sim. Esquerda: não. Para cima: talvez.</p>
</article>

<style>
  .card {
    position: relative;
    margin-top: 16px;
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: var(--r-lens);
    padding: 26px 26px 30px;
    min-height: 180px;
    transition: border-color 0.12s ease;
  }
  blockquote {
    margin: 0;
    font-size: var(--step-3);
    line-height: 1.3;
    font-weight: 600;
    max-width: 30ch;
    overflow-wrap: anywhere;
    white-space: pre-line;
  }
  .stamp {
    position: absolute;
    top: 14px;
    right: 16px;
    font-weight: 800;
    font-size: var(--step-1);
    padding: 4px 10px;
    border-radius: 8px;
    border: 2px solid currentColor;
  }
  .card.yes {
    border-color: var(--ink);
  }
  .card.no .stamp {
    color: var(--ink-3);
  }
  .swipe-help {
    display: none;
    position: absolute;
    left: 18px;
    right: 18px;
    bottom: 12px;
    margin: 0;
    font-size: var(--step--1);
    color: var(--ink-3);
  }
  @media (pointer: coarse) {
    .swipe-help {
      display: block;
    }
  }
  @media (max-width: 760px) {
    .card {
      padding: 20px 18px 24px;
      min-height: 40vh;
    }
    blockquote {
      font-size: var(--step-2);
    }
  }
</style>
