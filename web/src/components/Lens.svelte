<script>
  // One "lens" of the phoropter: a big letter with chromatic fringes that snap into focus when chosen.
  // Click/tap directly picks this side (Shift+click picks strongly); ScaleBar below gives full 1-5 control.
  let { letter = "", tone = "a", state = "", wide = false, interactive = false, onPick = null, children } = $props();

  function handleClick(e) {
    if (!interactive || !onPick) return;
    if (window.getSelection?.()?.toString().trim()) return;
    onPick(!!e.shiftKey);
  }

  function handleKey(e) {
    if (!interactive || !onPick) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onPick(!!e.shiftKey);
    }
  }
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<article
  class="lens tone-{tone} {state}"
  class:wide
  class:interactive
  role={interactive ? "button" : undefined}
  tabindex={interactive ? 0 : undefined}
  aria-label={interactive && letter ? `Escolher opção ${letter}` : undefined}
  onclick={handleClick}
  onkeydown={handleKey}
>
  {#if letter}
    <span class="letter" aria-hidden="true" data-l={letter}>{letter}</span>
    <span class="visually-hidden">Opção {letter}</span>
  {/if}
  <div class="body">{@render children?.()}</div>
  {#if interactive && letter}
    <span class="tap-hint" aria-hidden="true">Escolher {letter}</span>
  {/if}
</article>

<style>
  .lens {
    position: relative;
    background: var(--paper-2);
    border: 1.5px solid var(--line);
    border-radius: var(--r-lens);
    padding: 18px 20px 22px 72px;
    min-height: 112px;
    box-shadow: var(--shadow-lens);
    transition: border-color 0.14s ease, background 0.14s ease, opacity 0.14s ease, transform 0.08s ease;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  .lens.interactive {
    cursor: pointer;
    -webkit-tap-highlight-color: transparent;
  }
  .lens.interactive:active {
    transform: scale(0.99);
  }
  .lens.tone-a.interactive:hover {
    border-color: color-mix(in srgb, var(--a) 70%, var(--line));
    background: color-mix(in srgb, var(--a-soft) 28%, var(--paper-2));
  }
  .lens.tone-b.interactive:hover {
    border-color: color-mix(in srgb, var(--b) 70%, var(--line));
    background: color-mix(in srgb, var(--b-soft) 28%, var(--paper-2));
  }
  .lens.wide {
    padding-left: 22px;
  }
  .letter {
    position: absolute;
    left: 18px;
    top: 12px;
    font-size: var(--step-5);
    font-weight: 800;
    line-height: 1;
    letter-spacing: -0.02em;
    transition: text-shadow 0.16s ease, opacity 0.16s ease;
    user-select: none;
  }
  .tone-a .letter {
    color: var(--a);
    text-shadow: 3px 1px 0 color-mix(in srgb, var(--b) 35%, transparent);
  }
  .tone-b .letter {
    color: var(--b);
    text-shadow: -3px 1px 0 color-mix(in srgb, var(--a) 35%, transparent);
  }
  .chosen .letter {
    text-shadow: 0 0 0 transparent;
  }
  .tone-a.chosen {
    border-color: var(--a);
    background: color-mix(in srgb, var(--a-soft) 65%, var(--paper-2));
  }
  .tone-b.chosen {
    border-color: var(--b);
    background: color-mix(in srgb, var(--b-soft) 65%, var(--paper-2));
  }
  .dim {
    opacity: 0.4;
  }
  .dim .letter {
    filter: blur(1.5px);
  }
  .tap-hint {
    position: absolute;
    right: 14px;
    bottom: 8px;
    font-size: 0.74rem;
    font-weight: 700;
    opacity: 0;
    color: var(--ink-3);
    transition: opacity 0.12s ease;
    pointer-events: none;
  }
  .lens.tone-a.interactive:hover .tap-hint {
    opacity: 0.9;
    color: var(--a);
  }
  .lens.tone-b.interactive:hover .tap-hint {
    opacity: 0.9;
    color: var(--b);
  }
  @media (pointer: coarse) {
    .tap-hint {
      display: none;
    }
  }
  @media (max-width: 760px) {
    .lens {
      padding: 15px 16px 16px 54px;
      min-height: 82px;
    }
    .letter {
      font-size: 2.25rem;
      left: 14px;
      top: 12px;
    }
  }
</style>
