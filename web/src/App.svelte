<script>
  import { onMount } from "svelte";
  import { api } from "./lib/api.js";
  import { route, go } from "./lib/route.svelte.js";
  import JudgeView from "./views/JudgeView.svelte";
  import ModelsView from "./views/ModelsView.svelte";
  import StatsView from "./views/StatsView.svelte";
  import LabView from "./views/LabView.svelte";

  const THEME_STORE = "prism-judge-theme";
  let config = $state(null);
  let error = $state("");
  let progress = $state({ today: 0, target: 50, streak: 0 });
  let poolOpen = $state({});
  let keeperRunning = $state(false);
  let theme = $state("auto"); // 'auto' | 'light' | 'dark'

  function applyTheme(t) {
    theme = t;
    const root = document.documentElement;
    if (t === "light" || t === "dark") root.setAttribute("data-theme", t);
    else root.removeAttribute("data-theme");
    try {
      localStorage.setItem(THEME_STORE, t);
    } catch {
      /* ignore */
    }
  }

  function cycleTheme() {
    const isDark =
      theme === "dark" || (theme === "auto" && window.matchMedia?.("(prefers-color-scheme: dark)").matches);
    applyTheme(isDark ? "light" : "dark");
  }

  async function refreshProgress() {
    try {
      const s = await api.stats();
      progress = { today: s.today, target: s.daily_target, streak: s.streak_days || 0 };
      const counts = {};
      for (const t of s.tasks || []) counts[t.task_type] = t.pool_open;
      poolOpen = counts;
      keeperRunning = !!s.keeper?.running;
    } catch {
      /* stats are optional for judging */
    }
  }

  onMount(async () => {
    try {
      const saved = localStorage.getItem(THEME_STORE);
      if (saved === "light" || saved === "dark") applyTheme(saved);
    } catch {
      /* ignore */
    }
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
  const goalMet = $derived(progress.today >= progress.target);
  const nav = [
    { id: "julgar", label: "Julgar" },
    { id: "modelos", label: "Modelos" },
    { id: "numeros", label: "Números" },
    { id: "bancada", label: "Bancada" },
  ];
</script>

<div class="progress-hairline" class:done={goalMet} style="--pct: {pct}%" aria-hidden="true"></div>

<header class="bar">
  <a class="mark" href="#/modelos" aria-label="Prism Lab, modelos e benchmarks">
    <svg viewBox="0 0 32 32" width="24" height="24" aria-hidden="true">
      <path d="M16 4 L28 26 H4 Z" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round" />
      <path d="M1 17 L12.5 17" stroke="currentColor" stroke-width="2" />
      <path d="M19 15 L31 10" stroke="var(--a)" stroke-width="2.2" />
      <path d="M19.5 17.6 L31 19.4" stroke="var(--b)" stroke-width="2.2" />
    </svg>
    <span>Prism Lab</span>
  </a>
  <nav aria-label="Seções">
    {#each nav as n}
      <a href="#/{n.id}" class:active={route.view === n.id} aria-current={route.view === n.id ? "page" : undefined}>{n.label}</a>
    {/each}
  </nav>
  <div class="right">
    <div class="today" class:done={goalMet} title="Julgamentos hoje">
      {#if goalMet}<span class="check" aria-hidden="true">✓</span>{/if}
      <strong>{progress.today}</strong><span class="long">&nbsp;de {progress.target} hoje</span><span class="short">/{progress.target}</span>
    </div>
    <button
      class="theme-btn"
      onclick={cycleTheme}
      title="Alternar tema claro/escuro"
      aria-label="Alternar tema claro ou escuro"
    >
      <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">
        <circle cx="10" cy="10" r="7" fill="none" stroke="currentColor" stroke-width="1.8" />
        <path d="M10 3 A7 7 0 0 1 10 17 Z" fill="currentColor" />
      </svg>
    </button>
  </div>
</header>

<main>
  {#if error === "unauthorized"}
    <section class="notice">
      <h1>Falta a chave de acesso</h1>
      <p>No celular, abra o endereço completo que o <code>./judge --lan</code> mostrou no terminal (ele termina em <code>?k=…</code>). A chave fica salva neste aparelho.</p>
    </section>
  {:else if error}
    <section class="notice">
      <h1>O servidor não respondeu</h1>
      <p>{error}. Confira se <code>./judge</code> está rodando.</p>
    </section>
  {:else if !config}
    <p class="loading">Carregando…</p>
  {:else if route.view === "modelos"}
    <ModelsView tab={route.arg} />
  {:else if route.view === "numeros"}
    <StatsView {config} />
  {:else if route.view === "bancada"}
    <LabView tab={route.arg} />
  {:else}
    <JudgeView
      {config}
      task={route.arg}
      {poolOpen}
      {keeperRunning}
      onProgress={(t, counts, running) => {
        progress.today = t;
        if (counts) poolOpen = counts;
        if (running !== undefined) keeperRunning = running;
      }}
      onPoolSync={(counts, running) => {
        if (counts) poolOpen = { ...poolOpen, ...counts };
        if (running !== undefined) keeperRunning = running;
      }}
      onTask={(t) => go("julgar", t)}
    />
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
    transition: width 0.35s ease, background-color 0.3s ease;
  }
  .progress-hairline.done::after {
    background: var(--ok);
  }
  .bar {
    max-width: var(--maxw);
    margin: 0 auto;
    padding: 12px var(--gutter) 6px;
    display: flex;
    align-items: center;
    gap: 18px;
  }
  .mark {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    text-decoration: none;
    font-weight: 750;
    letter-spacing: -0.01em;
    font-size: var(--step-1);
  }
  nav {
    display: flex;
    gap: 2px;
  }
  nav a {
    text-decoration: none;
    color: var(--ink-2);
    padding: 6px 12px;
    border-radius: 999px;
    font-weight: 600;
    font-size: var(--step--1);
    transition: background-color 0.12s ease, color 0.12s ease;
  }
  nav a:hover {
    color: var(--ink);
  }
  nav a.active {
    color: var(--ink);
    background: var(--paper-3);
  }
  .right {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .today {
    color: var(--ink-2);
    white-space: nowrap;
    font-size: var(--step--1);
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--paper-2);
    border: 1px solid var(--line);
    display: inline-flex;
    align-items: baseline;
  }
  .today.done {
    background: var(--ok-soft);
    border-color: color-mix(in srgb, var(--ok) 40%, transparent);
    color: var(--ok);
  }
  .today.done strong {
    color: var(--ok);
  }
  .check {
    margin-right: 4px;
    font-weight: 800;
  }
  .today .short {
    display: none;
  }
  .today strong {
    color: var(--ink);
    font-size: var(--step-0);
  }
  .theme-btn {
    width: 34px;
    height: 34px;
    border-radius: 999px;
    border: 1px solid var(--line);
    background: var(--paper-2);
    color: var(--ink-2);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0;
    transition: color 0.12s ease, border-color 0.12s ease;
  }
  .theme-btn:hover {
    color: var(--ink);
    border-color: var(--ink-3);
  }
  main {
    max-width: var(--maxw);
    margin: 0 auto;
    padding: 0 var(--gutter) 32px;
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
      gap: 8px;
      padding-top: 10px;
    }
    .mark span {
      display: none;
    }
    nav a {
      padding: 6px 9px;
    }
    .today .long {
      display: none;
    }
    .today .short {
      display: inline;
    }
  }
</style>
