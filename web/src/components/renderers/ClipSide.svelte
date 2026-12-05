<script>
  let { side } = $props();
  const dur = $derived.by(() => {
    const s = Math.round(side?.duration_sec || 0);
    if (!s) return "";
    return s >= 60 ? `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s` : `${s} s`;
  });
</script>

<h3 class="title">{side?.title || "sem título"}</h3>
<p class="summary">{side?.summary}</p>
{#if dur}<p class="dur">{dur}</p>{/if}

<style>
  .title {
    margin: 0 0 8px;
    font-size: var(--step-1);
    line-height: 1.3;
    font-weight: 750;
    overflow-wrap: anywhere;
  }
  .summary {
    margin: 0;
    color: var(--ink-2);
    font-size: var(--step--1);
    line-height: 1.55;
    max-width: 62ch;
  }
  .dur {
    margin: 10px 0 0;
    font-size: var(--step--1);
    color: var(--ink-3);
  }
</style>
