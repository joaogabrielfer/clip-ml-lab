<script>
  // Point estimate + interval on a 0-100% track with a reference line (chance = 50%).
  let { value = null, lo = null, hi = null, ref = 0.5, tone = "ink", label = "" } = $props();
  const pct = (x) => `${Math.max(0, Math.min(100, x * 100))}%`;
</script>

<div class="ib" role="img" aria-label={label}>
  <div class="track">
    <span class="ref" style="left: {pct(ref)}"></span>
    {#if lo !== null && hi !== null}
      <span class="ci tone-{tone}" style="left: {pct(lo)}; width: calc({pct(hi)} - {pct(lo)})"></span>
    {/if}
    {#if value !== null}
      <span class="pt tone-{tone}" style="left: {pct(value)}"></span>
    {/if}
  </div>
  <div class="ticks"><span>0%</span><span>50%</span><span>100%</span></div>
</div>

<style>
  .ib {
    width: 100%;
    max-width: 320px;
  }
  .track {
    position: relative;
    height: 14px;
    border-radius: 7px;
    background: var(--paper-3);
  }
  .ref {
    position: absolute;
    top: -3px;
    bottom: -3px;
    width: 2px;
    background: var(--ink-3);
    transform: translateX(-1px);
  }
  .ci {
    position: absolute;
    top: 3px;
    height: 8px;
    border-radius: 4px;
    opacity: 0.35;
  }
  .pt {
    position: absolute;
    top: 1px;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    transform: translateX(-6px);
    border: 2px solid var(--paper);
  }
  .tone-ink {
    background: var(--ink);
  }
  .tone-a {
    background: var(--a);
  }
  .ticks {
    display: flex;
    justify-content: space-between;
    font-size: 0.7rem;
    color: var(--ink-3);
    margin-top: 3px;
  }
</style>
