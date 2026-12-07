<script>
  // Response scale rendered from the format definition (models/judge_tasks.json).
  let { format, flash = "", pickedKey = "", onPick } = $props();

  function toneOf(o) {
    if (format.kind === "pairwise") {
      if (o.value === 0) return "tie";
      const top = Math.max(...format.options.map((x) => Math.abs(x.value)));
      const strong = Math.abs(o.value) === top && top > 1;
      return (o.value < 0 ? "a" : "b") + (strong ? " strong" : "");
    }
    if (format.kind === "label") return { yes: "yes", maybe: "tie", no: "no" }[o.choice] || "tie";
    return "rate";
  }
</script>

<div class="scale kind-{format.kind}" role="group" aria-label={format.label} style="--n: {format.options.length}">
  {#each format.options as o}
    <button
      class="opt {toneOf(o)}"
      class:hit={pickedKey === o.key && flash !== ""}
      onclick={() => onPick(o)}
      aria-keyshortcuts={o.key}
    >
      <span class="lbl">{o.label}</span>
      <kbd>{o.key}</kbd>
    </button>
  {/each}
</div>

<style>
  .scale {
    display: grid;
    grid-template-columns: repeat(var(--n), 1fr);
    gap: 7px;
  }
  .opt {
    min-height: 56px;
    border-radius: var(--r-ctl);
    border: 1.5px solid var(--line);
    background: var(--paper-2);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 4px;
    font-weight: 700;
    font-size: var(--step-0);
    transition: transform 0.08s ease, background 0.12s ease, border-color 0.12s ease;
    -webkit-tap-highlight-color: transparent;
  }
  .opt:active,
  .opt.hit {
    transform: scale(0.96);
  }
  .opt.a {
    color: var(--a);
    background: var(--a-soft);
    border-color: color-mix(in srgb, var(--a) 35%, transparent);
  }
  .opt.a.strong {
    background: var(--a);
    color: var(--a-ink);
    border-color: var(--a);
  }
  .opt.b {
    color: var(--b);
    background: var(--b-soft);
    border-color: color-mix(in srgb, var(--b) 35%, transparent);
  }
  .opt.b.strong {
    background: var(--b);
    color: var(--b-ink);
    border-color: var(--b);
  }
  .opt.tie {
    color: var(--ink-2);
    background: var(--tie-soft);
  }
  .opt.yes {
    background: var(--ink);
    color: var(--paper);
    border-color: var(--ink);
  }
  .opt.no {
    background: var(--paper-2);
    border: 2px solid var(--ink);
    color: var(--ink);
  }
  .opt.rate.hit {
    background: var(--ink);
    color: var(--paper);
    border-color: var(--ink);
  }
  .opt:hover {
    filter: brightness(0.96);
  }
  .opt kbd {
    font-weight: 600;
  }
  @media (max-width: 760px) {
    .scale {
      gap: 5px;
    }
    .opt {
      min-height: 62px;
      font-size: var(--step--1);
      padding: 0 3px;
    }
    .kind-label .opt {
      font-size: var(--step-1);
    }
  }
</style>
