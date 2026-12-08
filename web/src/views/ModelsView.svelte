<script>
  import { onDestroy, onMount } from "svelte";
  import { api } from "../lib/api.js";
  import { go } from "../lib/route.svelte.js";

  let { tab = "" } = $props();
  let data = $state(null);
  let error = $state("");
  let running = $state(false);
  let pollTimer = null;

  const activeTab = $derived(["ranking", "suite", "familia"].includes(tab) ? tab : "ranking");

  const pct = (v, d = 1) => (v === null || v === undefined ? "–" : `${(Number(v) * 100).toFixed(d)}%`);
  const num = (v, d = 3) => (v === null || v === undefined ? "–" : `${Number(v) >= 0 && d === 4 ? "+" : ""}${Number(v).toFixed(d)}`);
  const fmtDate = (iso) => {
    if (!iso) return "–";
    try {
      return new Date(iso).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" });
    } catch {
      return iso;
    }
  };

  function statusMeta(st) {
    const map = {
      champion: { label: "Champion", tone: "ok" },
      previous_champion: { label: "Campeão Anterior", tone: "tie" },
      active_fast_filter: { label: "Filtro Rápido", tone: "a" },
      active_tie_breaker: { label: "Desempate", tone: "a" },
      active_studio: { label: "Estúdio Ativo", tone: "a" },
      active_post_edit_critic: { label: "Crítico Pós-Edição", tone: "a" },
      active_discovery_engine: { label: "Descoberta Ativa", tone: "ok" },
      active_benchmark_harness: { label: "Benchmark", tone: "ok" },
      draft_mode_human_review: { label: "Modo Rascunho", tone: "warn" },
      active_human_in_the_loop_tool: { label: "Hub Ativo", tone: "ok" },
      legacy_baseline: { label: "Baseline Legado", tone: "tie" },
      rejected_overfit: { label: "Rejeitado (Overfit)", tone: "b" },
    };
    return map[st] || { label: st || "–", tone: "tie" };
  }

  async function load() {
    try {
      const res = await api.overview();
      data = res;
      running = !!res.bench?.running;
      error = "";
      if (running && !pollTimer) {
        pollTimer = setInterval(load, 2500);
      } else if (!running && pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    } catch (e) {
      error = e.message;
    }
  }

  async function triggerBench() {
    try {
      running = true;
      await api.runBench();
      if (!pollTimer) pollTimer = setInterval(load, 2500);
    } catch (e) {
      running = false;
      error = e.message;
    }
  }

  onMount(load);
  onDestroy(() => {
    if (pollTimer) clearInterval(pollTimer);
  });

  const lb = $derived(data?.leaderboard || null);
  const reg = $derived(data?.registry || null);
  const gates = $derived(lb?.promotion_gates?.gates || {});
  const gateEntries = $derived(Object.entries(gates));
  const gatesPassed = $derived(gateEntries.filter(([, ok]) => ok).length);

  const rankingOrder = [
    "lume-farol-2.1",
    "lume-farol-2.0",
    "lume-farol-2.0-pca16",
    "lume-bateia-1.2",
    "lume-bateia-1.0",
    "baseline-duration-only",
    "lume-quilate-1.0",
    "lume-quilate-1.0-qlora",
  ];

  const rankingRows = $derived.by(() => {
    if (!lb) return [];
    const cv = lb.tracks?.own_5fold_cv?.models || {};
    const bt = lb.tracks?.own_blind_temporal?.models || {};
    const ext = lb.tracks?.unseen_external_creators?.models || {};
    const seen = new Set();
    const out = [];
    for (const id of [...rankingOrder, ...Object.keys(cv), ...Object.keys(bt)]) {
      if (seen.has(id)) continue;
      seen.add(id);
      if (!cv[id] && !bt[id]) continue;
      out.push({ id, cv: cv[id] || null, bt: bt[id] || null, ext: ext[id] || null });
    }
    return out;
  });

  const prospectiveRows = $derived.by(() => {
    const p = lb?.tracks?.prospective_live || {};
    return Object.entries(p).map(([id, v]) => ({ id, ...v }));
  });

  const eco = $derived(lb?.tracks?.ecosystem_health || {});
  const rep = $derived(eco["lume-faisca-1.0"] || eco["prism-reply-1.0"] || {});
  const rts = $derived(rep.target_scorer || {});
  const rrk = $derived(rep.reply_ranker || {});
  const rexp = $derived(rep.experiment || {});
  const cut = $derived(eco["lume-talhe-1.0"] || eco["prism-cutter-1.0"] || {});
  const qui = $derived(eco["lume-lapida-1.0"] || eco["prism-quill-1.0"] || {});
  const jdg = $derived(eco["lume-crivo-1.0"] || eco["prism-judge-1.0"] || {});
  const tel = $derived(eco.telemetry_store || {});
  const ds = $derived(lb?.dataset_summary || {});

  const champCv = $derived(lb ? lb.tracks?.own_5fold_cv?.models?.[lb.active_champion] : null);
  const champBt = $derived(lb ? lb.tracks?.own_blind_temporal?.models?.[lb.active_champion] : null);
  const bestLive1d = $derived.by(() => {
    let best = null;
    for (const row of prospectiveRows) {
      const a = row.d1?.pairwise_acc_2x;
      if (a != null && (best === null || a > best.acc)) {
        best = { id: row.id, acc: a, n: row.d1?.n_graded || 0, pairs: row.d1?.n_pairs_2x || 0 };
      }
    }
    return best;
  });
</script>

{#if error}
  <p class="err">Erro ao carregar o Prism Lab: {error}</p>
{:else if !data}
  <p class="quiet">Carregando Prism Lab &amp; PrismBench…</p>
{:else}
  <section class="hero">
    <div>
      <p class="eyebrow">Lume Lab · {lb?.benchmark_version || "Lume Prova 1.0"}</p>
      <h1>Família Lume · Benchmarks &amp; Telemetria</h1>
      <p class="sub">
        {#if lb}
          Atualizado em {fmtDate(lb.generated_at_utc)} · Campeão ativo: <code>{lb.active_champion}</code> ·
          {ds.own_with_qwen3_emb_n ?? "–"}/{ds.own_mature_n ?? "–"} cortes próprios com embeddings ·
          {ds.ext_transcribed_n ?? "–"} cortes externos transcritos.
        {:else}
          Nenhum resultado do Lume Prova encontrado ainda. Clique em Rodar Lume Prova.
        {/if}
      </p>
    </div>
    <div class="hero-actions">
      <button class="btn primary" onclick={triggerBench} disabled={running}>
        {running ? "Rodando Lume Prova…" : "Rodar Lume Prova"}
      </button>
      {#if data.bench?.error}
        <p class="bench-err">{data.bench.error}</p>
      {:else if data.bench?.last}
        <p class="bench-note">Última execução pela UI às {data.bench.last}</p>
      {/if}
    </div>
  </section>

  {#if lb}
    <section class="kpis">
      <div class="kpi">
        <span class="k-label">Gates de Promoção</span>
        <strong class="k-val" class:ok={lb.promotion_gates?.all_passed}>{gatesPassed} / {gateEntries.length}</strong>
        <span class="k-sub">id/source overlap = {ds.leak_check?.id_overlap ?? 0} / {ds.leak_check?.source_overlap ?? 0}</span>
      </div>
      <div class="kpi">
        <span class="k-label">Campeão ({lb.active_champion})</span>
        <strong class="k-val">{pct(champCv?.overall?.pairwise_acc)}</strong>
        <span class="k-sub">5-Fold CV · Blind {pct(champBt?.overall?.pairwise_acc)}</span>
      </div>
      <div class="kpi">
        <span class="k-label">Realidade Prospectiva 1d</span>
        <strong class="k-val ok">{bestLive1d ? pct(bestLive1d.acc) : "–"}</strong>
        <span class="k-sub">{bestLive1d ? `${bestLive1d.id} · ${bestLive1d.n} posts (${bestLive1d.pairs} pares)` : "aguardando posts 24h"}</span>
      </div>
      <div class="kpi">
        <span class="k-label">Talhe 1.1 &amp; Crivo</span>
        <strong class="k-val">{cut.clips_audited ?? 0}/30 · {jdg.total_active_judgments ?? 0}</strong>
        <span class="k-sub">{cut.progress_to_talhe_1_1_pct ?? cut.progress_to_cutter_1_1_pct ?? 0}% pro Talhe 1.1 · {jdg.weight_versions ?? 0} versões de peso</span>
      </div>
    </section>
  {/if}

  <div class="tabs" role="tablist" aria-label="Visões do Lume Lab">
    <button role="tab" aria-selected={activeTab === "ranking"} class:active={activeTab === "ranking"} onclick={() => go("modelos", "ranking")}>
      Lume Prova Ranking
    </button>
    <button role="tab" aria-selected={activeTab === "suite"} class:active={activeTab === "suite"} onclick={() => go("modelos", "suite")}>
      Suite Completa (Faísca · Talhe · Lapida · Crivo)
    </button>
    <button role="tab" aria-selected={activeTab === "familia"} class:active={activeTab === "familia"} onclick={() => go("modelos", "familia")}>
      Família Lume &amp; Roadmap ({(reg?.models?.length || 0) + (reg?.tools?.length || 0)})
    </button>
  </div>

  {#if activeTab === "ranking" && lb}
    <section class="panel">
      <div class="panel-head">
        <h2>Track 1 &amp; 2 — Ranking no Canal Principal (Zero Vazamento)</h2>
        <span class="pill">5-Fold GroupKFold + Blind Temporal 25%</span>
      </div>
      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>Modelo</th>
              <th>5-Fold CV</th>
              <th>CV ≥60s</th>
              <th>EVQA (0.6ρ+0.4r)</th>
              <th>Coments ρ</th>
              <th>ECE / Brier</th>
              <th>Blind Temporal</th>
              <th>Blind ≥60s</th>
              <th>Lift A/B vs C</th>
            </tr>
          </thead>
          <tbody>
            {#each rankingRows as r}
              {@const isChamp = r.id === lb.active_champion}
              {@const isCand = r.id.includes("candidate")}
              {@const isRej = r.id.includes("qlora")}
              <tr class:champ={isChamp} class:cand={isCand} class:rej={isRej}>
                <td>
                  <code>{r.id}</code>
                  {#if isChamp}<span class="tag ok">champion</span>{/if}
                  {#if isCand}<span class="tag a">challenger</span>{/if}
                  {#if isRej}<span class="tag b">rejeitado</span>{/if}
                </td>
                <td>
                  {#if r.cv}
                    <div class="bar-cell">
                      <strong>{pct(r.cv.overall?.pairwise_acc, 2)}</strong>
                      <div class="mini-bar"><span style="width:{Math.min(100, (r.cv.overall?.pairwise_acc || 0) * 100)}%"></span></div>
                    </div>
                  {:else}–{/if}
                </td>
                <td>{pct(r.cv?.ge_60s?.pairwise_acc, 2)}</td>
                <td>{num(r.cv?.evqa_all?.evqa_composite, 4)}</td>
                <td>{num(r.cv?.spearman_comments, 4)}</td>
                <td>{r.cv ? `${r.cv.overall?.ece ?? "–"} / ${r.cv.overall?.brier ?? "–"}` : "–"}</td>
                <td>
                  {#if r.bt}
                    <div class="bar-cell">
                      <strong>{pct(r.bt.overall?.pairwise_acc, 2)}</strong>
                      <span class="muted">n={r.bt.overall?.n_pairs}</span>
                    </div>
                  {:else}–{/if}
                </td>
                <td>{pct(r.bt?.ge_60s?.pairwise_acc, 2)}</td>
                <td>{r.cv?.tier_ab_vs_c_view_lift != null ? `${r.cv.tier_ab_vs_c_view_lift.toFixed(1)}×` : "–"}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </section>

    <div class="two-col">
      <section class="panel">
        <div class="panel-head">
          <h2>Track 4 — Realidade Prospectiva (1d / 1w)</h2>
          <span class="pill ok">Zero hindsight</span>
        </div>
        <div class="prosp-list">
          {#each prospectiveRows as p}
            <div class="prosp-item">
              <div class="prosp-top">
                <code>{p.id}</code>
                <span>
                  <strong>{pct(p.d1?.pairwise_acc_2x, 1)}</strong>
                  <span class="muted">· EVQA {num(p.d1?.evqa_composite, 4)} · MAE {p.d1?.mae_percentile ?? "–"} · {p.d1?.n_graded ?? 0}/{p.n_logged} posts (1w: {p.w1?.n_graded ?? 0})</span>
                </span>
              </div>
              <div class="track">
                <div class="fill" style="width:{Math.min(100, (p.d1?.pairwise_acc_2x || 0) * 100)}%"></div>
                <div class="chance"></div>
              </div>
            </div>
          {/each}
        </div>
        <p class="note">Linha vertical = 50% (acaso). Predições gravadas ANTES da publicação e aferidas 24h depois.</p>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2>Track 3 — Criadores Externos Não Vistos</h2>
          <span class="pill">{lb.tracks?.unseen_external_creators?.n_channels ?? 0} canais</span>
        </div>
        <div class="scroll">
          <table>
            <thead>
              <tr><th>Modelo</th><th>≥3.2×</th><th>≥10×</th><th>Brier</th></tr>
            </thead>
            <tbody>
              {#each Object.entries(lb.tracks?.unseen_external_creators?.models || {}) as [id, em]}
                <tr>
                  <td><code>{id}</code></td>
                  <td>{pct(em.all_3x?.pairwise_acc, 2)} <span class="muted">({em.all_3x?.n_pairs ?? 0})</span></td>
                  <td>{pct(em.high_contrast_10x?.pairwise_acc, 2)}</td>
                  <td>{em.all_3x?.brier ?? "–"}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </section>
    </div>

    <section class="panel">
      <div class="panel-head">
        <h2>Track 6 — Gates Automáticos de Promoção &amp; Integridade</h2>
        <span class="pill" class:ok={lb.promotion_gates?.all_passed}>{lb.promotion_gates?.all_passed ? "TODOS APROVADOS" : "ATENÇÃO"}</span>
      </div>
      <div class="gates">
        {#each gateEntries as [name, ok]}
          <div class="gate" class:ok class:fail={!ok}>
            <span class="dot"></span>
            <code>{name}</code>
          </div>
        {/each}
      </div>
      <p class="note">
        SQLite: {tel.clips ?? "–"} clips · {tel.daily_metrics ?? "–"} snapshots diários · {tel.intraday_metrics ?? "–"} intraday ·
        {tel.predictions ?? "–"} predições · Mídia residual: {lb.tracks?.ops_and_safety?.forbidden_media_found ?? 0}.
      </p>
    </section>

  {:else if activeTab === "suite" && lb}
    <div class="suite-grid">
      <section class="panel">
        <div class="panel-head">
          <h2>Lume Faísca 1.0 — Alvo (Target Scorer)</h2>
          <span class="pill" class:ok={rts.promoted}>{rts.promoted ? "PROMOVIDO" : "FALLBACK"}</span>
        </div>
        <p class="note">Escolhe quais comentários merecem resposta (label 72h, sem contaminação de resposta do canal).</p>
        <div class="stat-grid">
          <div><span>AUC ≥1 resp</span><strong>{num(rts.group_5fold_auc_ge1, 4)}</strong><small>heurística: {num(rts.baseline_heuristic_auc_ge1, 4)}</small></div>
          <div><span>PR-AUC ≥3</span><strong>{num(rts.group_5fold_pr_auc_ge3, 4)}</strong><small>heurística: {num(rts.baseline_heuristic_pr_auc_ge3, 4)}</small></div>
          <div><span>Low-Likes AUC</span><strong>{num(rts.low_likes_auc_ge1, 4)}</strong><small>regime real de fila</small></div>
          <div><span>Barra da Fila</span><strong>{num(rts.queue_min_score, 3)}</strong><small>{rts.n_eligible ?? 0} coment. / {rts.n_clips ?? 0} clips</small></div>
        </div>
        {#if rts.tiers_oof?.A_top10}
          <table class="compact">
            <thead><tr><th>Tier OOF</th><th>n</th><th>Taxa ≥1 resp</th><th>Taxa ≥3 resp</th><th>Média resp</th></tr></thead>
            <tbody>
              {#each Object.entries(rts.tiers_oof) as [tier, t]}
                <tr>
                  <td><code>{tier}</code></td>
                  <td>{t.n}</td>
                  <td><strong>{pct(t.reply_rate_ge1, 1)}</strong></td>
                  <td>{pct(t.reply_rate_ge3, 1)}</td>
                  <td>{t.mean_viewer_replies}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2>Lume Faísca 1.0 — Ranker &amp; Experimento Causal</h2>
          <span class="pill" class:ok={rrk.promoted} class:warn={!rrk.promoted}>{rrk.promoted ? "PROMOVIDO" : "GATE ATIVO"}</span>
        </div>
        <p class="note">Ranqueia candidatos Best-of-N (`gemma2:9b`) usando engajamento real + julgamentos do dono.</p>
        <div class="stat-grid">
          <div><span>OOF Geral</span><strong>{pct(rrk.oof_acc_all, 1)}</strong><small>heurística: {pct(rrk.baseline_heuristic_all, 1)}</small></div>
          <div><span>OOF Dono</span><strong>{pct(rrk.oof_acc_owner, 1)}</strong><small>heurística: {pct(rrk.baseline_heuristic_owner, 1)}</small></div>
          <div><span>Pares Treino</span><strong>{rrk.n_pairs_total ?? 0}</strong><small>{rrk.n_pairs_owner ?? 0} dono · {rrk.n_groups ?? 0} grupos</small></div>
          <div><span>Experimento Causal</span><strong>{rexp.experiment_arms?.treated ?? 0} T / {rexp.experiment_arms?.control_holdout ?? 0} C</strong><small>{rexp.tau_hat_ready ? "tau_hat pronto" : "precisa ≥5 por braço"}</small></div>
        </div>
        <p class="note">
          Banco de comentários: {rexp.comments_total ?? 0} comentários ({rexp.external_channels ?? 0} canais externos, {rexp.harvested_videos ?? 0} vídeos) ·
          Respostas postadas: {rexp.posted_replies ?? 0}.
        </p>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2>Lume Talhe 1.0 — Crítico Pós-Edição</h2>
          <span class="pill a">{cut.clips_audited ?? 0}/30 pro Talhe 1.1</span>
        </div>
        <div class="progress-wrap">
          <div class="track"><div class="fill ok-fill" style="width:{cut.progress_to_talhe_1_1_pct ?? cut.progress_to_cutter_1_1_pct ?? 0}%"></div></div>
          <span class="muted">{cut.progress_to_talhe_1_1_pct ?? cut.progress_to_cutter_1_1_pct ?? 0}% para aprendizado automático de <code>edit_policy.json</code></span>
        </div>
        <div class="stat-grid">
          <div><span>Score Mediano</span><strong>{cut.median_edit_score ?? "–"}</strong><small>0–100 · silêncio {cut.median_first_speech_delay_sec ?? "–"}s</small></div>
          <div><span>Cortes / min → Views</span><strong>ρ = {num(cut.spearman_vpm_vs_views, 3)}</strong><small>mediana {cut.median_visual_changes_per_min ?? "–"} cortes/min</small></div>
          <div><span>Score → Comentários</span><strong>ρ = {num(cut.spearman_score_vs_comments, 3)}</strong><small>n={cut.mature_matched ?? 0} maduros</small></div>
          <div><span>Score → Views</span><strong>ρ = {num(cut.spearman_score_vs_views, 3)}</strong><small>estático {cut.median_longest_static_shot_sec ?? "–"}s</small></div>
        </div>
        <p class="note">
          Status: {#each Object.entries(cut.by_status || {}) as [st, v]}<code>{st}</code>: {v.n} (média {v.mean_score})&nbsp;{/each}
        </p>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h2>Lume Lapida 1.0 &amp; Lume Crivo 1.0</h2>
          <span class="pill ok">Ativos</span>
        </div>
        <div class="stat-grid">
          <div><span>Lapida Gate Factual</span><strong>{pct(qui.factual_gate_pass_rate, 1)}</strong><small>{qui.total_variants_passed_factual_gate ?? "–"}/{qui.total_variants_generated ?? "–"} títulos</small></div>
          <div><span>Lapida Latência</span><strong>{qui.median_latency_sec ?? "–"} s</strong><small>inflação artificial: {qui.mean_score_lift_vs_baseline ?? 0}</small></div>
          <div><span>Crivo Julgamentos</span><strong>{jdg.total_active_judgments ?? 0}</strong><small>versão peso: {jdg.weight_version ?? "–"}</small></div>
          <div><span>Sequência Crivo</span><strong>{jdg.streak_days ?? 0} d</strong><small>hoje: {jdg.today ?? 0}/{jdg.daily_target ?? 50}</small></div>
        </div>
        {#if jdg.tasks?.length}
          <table class="compact">
            <thead><tr><th>Tarefa Judge</th><th>Julgados</th><th>Fila</th><th>Peso</th><th>Consistência</th></tr></thead>
            <tbody>
              {#each jdg.tasks as jt}
                <tr>
                  <td>{jt.label}</td>
                  <td><strong>{jt.n_total}</strong></td>
                  <td>{jt.pool_open}</td>
                  <td>{Number(jt.weight_all ?? jt.prior_weight).toFixed(2)}</td>
                  <td>{jt.repeat_n ? `${pct(jt.repeat_agreement, 0)} (${jt.repeat_n})` : "–"}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}
      </section>
    </div>

  {:else if activeTab === "familia" && reg}
    <section class="cards-grid">
      {#each [...(reg.models || []), ...(reg.tools || [])] as m}
        {@const sm = statusMeta(m.status)}
        <article class="model-card">
          <div class="mc-head">
            <div>
              <h3>{m.display_name}</h3>
              <code class="mc-id">{m.id}</code>
            </div>
            <span class="tag {sm.tone}">{sm.label}</span>
          </div>
          <p class="mc-desc">{m.symbolism}</p>
          <p class="mc-arch"><strong>Arquitetura:</strong> {m.architecture}</p>
          {#if m.cli}
            <p class="mc-cli"><code>{m.cli}</code></p>
          {/if}
          {#if m.metrics && Object.keys(m.metrics).length}
            <div class="mc-metrics">
              {#each Object.entries(m.metrics) as [k, v]}
                {#if v !== null && v !== undefined}
                  <span><small>{k}</small> <strong>{typeof v === "number" && v > 0 && v <= 1 ? pct(v, 1) : v}</strong></span>
                {/if}
              {/each}
            </div>
          {/if}
        </article>
      {/each}
    </section>

    {#if reg.planned_versions?.length}
      <section class="panel">
        <div class="panel-head">
          <h2>Próximas Versões Planejadas</h2>
          <span class="pill">Roadmap Prism</span>
        </div>
        <div class="roadmap">
          {#each reg.planned_versions as pv}
            <div class="rm-item">
              <div class="rm-top">
                <strong>{pv.display_name}</strong>
                <span class="pill">{pv.target_window}</span>
              </div>
              <p class="note">{pv.upgrade}</p>
            </div>
          {/each}
        </div>
      </section>
    {/if}
  {/if}
{/if}

<style>
  .hero {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    margin: 18px 0 16px;
  }
  .eyebrow {
    margin: 0 0 4px;
    font-size: var(--step--1);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-3);
    font-weight: 700;
  }
  h1 {
    margin: 0;
    font-size: var(--step-3);
    line-height: 1.15;
  }
  h2 {
    margin: 0;
    font-size: var(--step-1);
  }
  h3 {
    margin: 0;
    font-size: var(--step-0);
  }
  .sub,
  .note {
    color: var(--ink-2);
    font-size: var(--step--1);
    margin: 6px 0 0;
  }
  .hero-actions {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 4px;
  }
  .btn.primary {
    background: var(--a);
    color: var(--a-ink);
    border: 0;
    border-radius: var(--r-ctl);
    padding: 9px 16px;
    font-weight: 700;
    font-size: var(--step--1);
  }
  .btn.primary:disabled {
    opacity: 0.6;
    cursor: progress;
  }
  .bench-note {
    margin: 0;
    font-size: 0.78rem;
    color: var(--ink-3);
  }
  .bench-err,
  .err {
    color: var(--b);
    font-size: var(--step--1);
  }
  .quiet {
    color: var(--ink-3);
    text-align: center;
    margin-top: 12vh;
  }
  .kpis {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  @media (max-width: 780px) {
    .kpis {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
  .kpi {
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: var(--r-lens);
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    box-shadow: var(--shadow-lens);
  }
  .k-label {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-3);
    font-weight: 700;
  }
  .k-val {
    font-size: var(--step-2);
    font-weight: 800;
    line-height: 1.2;
  }
  .k-val.ok {
    color: var(--ok);
  }
  .k-sub {
    font-size: 0.78rem;
    color: var(--ink-2);
  }
  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 14px;
  }
  .tabs button {
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 7px 14px;
    font-size: var(--step--1);
    font-weight: 650;
    color: var(--ink-2);
  }
  .tabs button.active {
    background: var(--ink);
    color: var(--paper);
    border-color: var(--ink);
  }
  .panel {
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: var(--r-lens);
    padding: 16px 18px;
    margin-bottom: 14px;
    box-shadow: var(--shadow-lens);
  }
  .panel-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
  }
  .pill,
  .tag {
    display: inline-flex;
    align-items: center;
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 0.74rem;
    font-weight: 700;
    background: var(--paper-3);
    color: var(--ink-2);
  }
  .pill.ok,
  .tag.ok {
    background: var(--ok-soft);
    color: var(--ok);
  }
  .pill.a,
  .tag.a {
    background: var(--a-soft);
    color: var(--a);
  }
  .pill.warn,
  .tag.warn {
    background: var(--warn-soft);
    color: var(--warn);
  }
  .tag.b {
    background: var(--b-soft);
    color: var(--b);
  }
  .scroll {
    overflow-x: auto;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: var(--step--1);
  }
  th,
  td {
    text-align: left;
    padding: 8px 9px;
    border-bottom: 1px solid var(--line);
    white-space: nowrap;
  }
  th {
    color: var(--ink-3);
    font-weight: 700;
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  tr.champ td {
    background: color-mix(in srgb, var(--ok-soft) 35%, transparent);
  }
  tr.cand td {
    background: color-mix(in srgb, var(--a-soft) 32%, transparent);
  }
  tr.rej td {
    opacity: 0.72;
  }
  .bar-cell {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .mini-bar {
    width: 56px;
    height: 6px;
    border-radius: 999px;
    background: var(--paper-3);
    overflow: hidden;
  }
  .mini-bar span {
    display: block;
    height: 100%;
    background: var(--a);
    border-radius: 999px;
  }
  .muted {
    color: var(--ink-3);
    font-size: 0.78rem;
  }
  .two-col,
  .suite-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }
  @media (max-width: 820px) {
    .two-col,
    .suite-grid {
      grid-template-columns: 1fr;
    }
  }
  .prosp-list {
    display: flex;
    flex-direction: column;
    gap: 11px;
  }
  .prosp-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 6px;
    font-size: var(--step--1);
    margin-bottom: 4px;
  }
  .track {
    position: relative;
    height: 10px;
    border-radius: 999px;
    background: var(--paper-3);
    overflow: hidden;
  }
  .fill {
    height: 100%;
    background: var(--a);
    border-radius: 999px;
  }
  .fill.ok-fill {
    background: var(--ok);
  }
  .chance {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 2px;
    background: var(--ink-3);
    opacity: 0.5;
  }
  .gates {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
  }
  @media (max-width: 780px) {
    .gates {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
  .gate {
    display: flex;
    align-items: center;
    gap: 7px;
    padding: 7px 10px;
    border-radius: var(--r-ctl);
    background: var(--paper-3);
    font-size: 0.8rem;
  }
  .gate.ok .dot {
    background: var(--ok);
  }
  .gate.fail .dot {
    background: var(--b);
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
  }
  .stat-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin: 12px 0;
  }
  .stat-grid > div {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .stat-grid span {
    font-size: 0.74rem;
    color: var(--ink-3);
    text-transform: uppercase;
    font-weight: 700;
  }
  .stat-grid strong {
    font-size: var(--step-1);
    font-weight: 800;
  }
  .stat-grid small {
    font-size: 0.75rem;
    color: var(--ink-2);
  }
  .progress-wrap {
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin-bottom: 10px;
  }
  .compact th,
  .compact td {
    padding: 6px 7px;
  }
  .cards-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 14px;
  }
  @media (max-width: 780px) {
    .cards-grid {
      grid-template-columns: 1fr;
    }
  }
  .model-card {
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: var(--r-lens);
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    box-shadow: var(--shadow-lens);
  }
  .mc-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
  }
  .mc-id {
    font-size: 0.78rem;
    color: var(--ink-3);
  }
  .mc-desc,
  .mc-arch {
    margin: 0;
    font-size: var(--step--1);
    color: var(--ink-2);
  }
  .mc-cli {
    margin: 0;
    padding: 6px 9px;
    border-radius: 8px;
    background: var(--paper);
    border: 1px solid var(--line);
    font-size: 0.76rem;
    overflow-x: auto;
  }
  .mc-metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 2px;
  }
  .mc-metrics span {
    background: var(--paper-3);
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 0.76rem;
  }
  .mc-metrics small {
    color: var(--ink-3);
  }
  .roadmap {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
  }
  @media (max-width: 780px) {
    .roadmap {
      grid-template-columns: 1fr;
    }
  }
  .rm-item {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    padding: 12px;
  }
  .rm-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  code {
    font-family: ui-monospace, monospace;
    font-size: 0.88em;
  }
</style>
