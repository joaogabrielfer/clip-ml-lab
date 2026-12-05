<script>
  // One "lens" of the phoropter: a big letter with chromatic fringes that snap into focus when chosen.
  let { letter = "", tone = "a", state = "", wide = false, children } = $props();
</script>

<article class="lens tone-{tone} {state}" class:wide>
  {#if letter}
    <span class="letter" aria-hidden="true" data-l={letter}>{letter}</span>
    <span class="visually-hidden">Opção {letter}</span>
  {/if}
  <div class="body">{@render children?.()}</div>
</article>

<style>
  .lens {
    position: relative;
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: var(--r-lens);
    padding: 18px 20px 20px 74px;
    min-height: 120px;
    transition: border-color 0.15s ease, background 0.15s ease, opacity 0.15s ease;
  }
  .lens.wide {
    padding-left: 20px;
  }
  .letter {
    position: absolute;
    left: 18px;
    top: 10px;
    font-size: var(--step-5);
    font-weight: 800;
    line-height: 1;
    letter-spacing: -0.02em;
  }
  /* chromatic aberration: the opposite fringe ghosts behind the letter */
  .tone-a .letter {
    color: var(--a);
    text-shadow: 3px 1px 0 color-mix(in srgb, var(--b) 35%, transparent);
  }
  .tone-b .letter {
    color: var(--b);
    text-shadow: -3px 1px 0 color-mix(in srgb, var(--a) 35%, transparent);
  }
  .letter {
    transition: text-shadow 0.16s ease, opacity 0.16s ease;
  }
  .chosen .letter {
    text-shadow: 0 0 0 transparent;
  }
  .tone-a.chosen {
    border-color: var(--a);
    background: color-mix(in srgb, var(--a-soft) 60%, var(--paper-2));
  }
  .tone-b.chosen {
    border-color: var(--b);
    background: color-mix(in srgb, var(--b-soft) 60%, var(--paper-2));
  }
  .dim {
    opacity: 0.45;
  }
  .dim .letter {
    filter: blur(1.5px);
  }
  @media (max-width: 760px) {
    .lens {
      padding: 14px 16px 16px 56px;
      min-height: 0;
    }
    .letter {
      font-size: 2.3rem;
      left: 14px;
      top: 10px;
    }
  }
</style>
