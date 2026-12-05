<script>
  import { onMount } from "svelte";
  import { api } from "./lib/api.js";
  import { route, go } from "./lib/route.svelte.js";
  import JudgeView from "./views/JudgeView.svelte";
  import StatsView from "./views/StatsView.svelte";
  import LabView from "./views/LabView.svelte";

  let config = $state(null);
  let error = $state("");
  let progress = $state({ today: 0, target: 50 });

  async function refreshProgress() {
    try {
      const s = await api.stats();
      progress = { today: s.today, target: s.daily_target };
    } catch {
      /* stats are optional for judging */
    }
  }

  onMount(async () => {
    try {
      const c = await api.config();
      config = c.config;
      progress.target = config.daily_target;
      refreshProgress();
    } catch (e) {
      error = e.status === 401 ? "unauthorized" : e.message;
    }
  });

  const pct = $derived(Math.min(100, (100 * progress.today) / Math.max(1, progress.target)));
  const nav = [
    { id: "julgar", label: "Julgar" },
    { id: "numeros", label: "Números" },
    { id: "bancada", label: "Bancada" },
  ];
</script>

<div class="progress-hairline" style="--pct: {pct}%" aria-hidden="true"></div>

<header class="bar">
  <a class="mark" href="#/julgar" aria-label="Prism Judge, início">
    <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true">
      <path d="M16 4 L28 26 H4 Z" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round" />
      <path d="M1 17 L12.5 17" stroke="currentColor" stroke-width="2" />
      <path d="M19 15 L31 10" stroke="var(--a)" stroke-width="2.2" />
      <path d="M19.5 17.6 L31 19.4" stroke="var(--b)" stroke-width="2.2" />
    </svg>
    <span>Prism Judge</span>
  </a>
  <nav aria-label="Seções">
    {#each nav as n}
      <a href="#/{n.id}" class:active={route.view === n.id} aria-current={route.view === n.id ? "page" : undefined}>{n.label}</a>
    {/each}
  </nav>
  <div class="today" title="Julgamentos hoje">
    <strong>{progress.today}</strong><span class="long">&nbsp;de {progress.target} hoje</span><span class="short">/{progress.target}</span>
  </div>
</header>

<main>
  {#if error === "unauthorized"}
    <section class="notice">
      <h1>Falta a chave de acesso</h1>
      <p>No celular, abra o endereço completo que o <code>judge_app.py --lan</code> mostrou no terminal (ele termina em <code>?k=…</code>). A chave fica salva neste aparelho.</p>
    </section>
  {:else if error}
    <section class="notice">
      <h1>O servidor não respondeu</h1>
      <p>{error}. Confira se <code>python3 scripts/judge_app.py</code> está rodando.</p>
    </section>
  {:else if !config}
    <p class="loading">Carregando…</p>
  {:else if route.view === "numeros"}
    <StatsView {config} />
  {:else if route.view === "bancada"}
    <LabView tab={route.arg} />
  {:else}
    <JudgeView {config} task={route.arg} onProgress={(t) => (progress.today = t)} onTask={(t) => go("julgar", t)} />
  {/if}
</main>

<style>
  .progress-hairline {
    position: fixed;
    inset: 0 0 auto 0;
    height: 3px;
    background: var(--paper-3);
    z-index: 30;
  }
  .progress-hairline::after {
    content: "";
    display: block;
    height: 100%;
    width: var(--pct);
    background: var(--ink);
    transition: width 0.4s ease;
  }
  .bar {
    max-width: var(--maxw);
    margin: 0 auto;
    padding: 14px var(--gutter) 6px;
    display: flex;
    align-items: center;
    gap: 22px;
  }
  .mark {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    text-decoration: none;
    font-weight: 750;
    letter-spacing: -0.01em;
    font-size: var(--step-1);
  }
  nav {
    display: flex;
    gap: 4px;
  }
  nav a {
    text-decoration: none;
    color: var(--ink-2);
    padding: 6px 12px;
    border-radius: 999px;
    font-weight: 600;
  }
  nav a:hover {
    color: var(--ink);
  }
  nav a.active {
    color: var(--ink);
    background: var(--paper-3);
  }
  .today {
    margin-left: auto;
    color: var(--ink-2);
    white-space: nowrap;
  }
  .today .short {
    display: none;
  }
  .today strong {
    color: var(--ink);
    font-size: var(--step-1);
  }
  main {
    max-width: var(--maxw);
    margin: 0 auto;
    padding: 0 var(--gutter) 40px;
  }
  .notice {
    max-width: 38rem;
    margin: 12vh auto 0;
  }
  .notice h1 {
    font-size: var(--step-3);
    line-height: 1.2;
  }
  .loading {
    color: var(--ink-3);
    margin-top: 20vh;
    text-align: center;
  }
  code {
    font-family: ui-monospace, monospace;
    font-size: 0.9em;
  }
  @media (max-width: 640px) {
    .bar {
      gap: 10px;
      padding-top: 12px;
    }
    .mark span {
      display: none;
    }
    nav a {
      padding: 6px 10px;
    }
    .today .long {
      display: none;
    }
    .today .short {
      display: inline;
    }
  }
</style>
