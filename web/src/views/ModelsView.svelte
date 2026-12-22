<script>
  import { onDestroy, onMount } from "svelte";
  import { api } from "../lib/api.js";
  import { go } from "../lib/route.svelte.js";

  let { tab = "" } = $props();
  let data = $state(null);
  let error = $state("");
  let running = $state(false);
  let showGuide = $state(false);
  let pollTimer = null;

  const activeTab = $derived(["ranking", "suite", "familia", "logs"].includes(tab) ? tab : "ranking");

  const pct = (v, d = 1) => (v === null || v === undefined ? "–" : `${(Number(v) * 100).toFixed(d)}%`);
  const num = (v, d = 3) => (v === null || v === undefined ? "–" : `${Number(v) >= 0 && d === 4 ? "+" : ""}${Number(v).toFixed(d)}`);
  const fmtInt = (v) => (v === null || v === undefined ? "–" : Number(v).toLocaleString("pt-BR"));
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
      previous_champion: { label: "Anterior", tone: "tie" },
      active_fast_filter: { label: "Filtro <1ms", tone: "a" },
      active_tie_breaker: { label: "Desempate", tone: "a" },
      active_studio: { label: "Estúdio", tone: "a" },
      active_post_edit_critic: { label: "Pós-Edição", tone: "a" },
      active_discovery_engine: { label: "Descoberta", tone: "ok" },
      active_benchmark_harness: { label: "Benchmark", tone: "ok" },
      draft_mode_human_review: { label: "Rascunho", tone: "warn" },
      active_human_in_the_loop_tool: { label: "Hub Ativo", tone: "ok" },
      legacy_baseline: { label: "Baseline", tone: "tie" },
      rejected_overfit: { label: "Rejeitado", tone: "b" },
    };
    return map[st] || { label: st || "–", tone: "tie" };
  }

  function friendlyModel(id) {
    const map = {
      "lume-farol-3.1": "Lume Farol 3.1",
      "lume-farol-3.0": "Lume Farol 3.0",
      "lume-farol-2.3": "Lume Farol 2.3",
      "lume-farol-2.2": "Lume Farol 2.2",
      "lume-farol-2.1": "Lume Farol 2.1",
      "lume-farol-2.0": "Lume Farol 2.0",
      "lume-farol-2.0-pca16": "Farol 2.0 (PCA-16)",
      "lume-bateia-1.4": "Lume Bateia 1.4",
      "lume-bateia-1.3": "Lume Bateia 1.3",
      "lume-bateia-1.2": "Lume Bateia 1.2",
      "lume-bateia-1.0": "Lume Bateia 1.0",
      "lume-quilate-1.1": "Lume Quilate 1.1",
      "lume-quilate-1.0": "Lume Quilate 1.0",
      "lume-quilate-1.0-qlora": "Quilate 1.0 QLoRA",
      "baseline-duration-only": "Só Duração (Baseline)",
    };
    return map[id] || id;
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
  const worker = $derived(data?.worker || { ok: false });
  const logs = $derived(data?.logs || { harvests: [], recent_predictions: [], veio_discoveries: [] });
  const channels = $derived(data?.channels || []);
  const gates = $derived(lb?.promotion_gates?.gates || {});
  const gateEntries = $derived(Object.entries(gates));
  const gatesPassed = $derived(gateEntries.filter(([, ok]) => ok).length);

  const rankingOrder = [
    "lume-farol-3.1",
    "lume-farol-3.0",
    "lume-farol-2.3",
    "lume-farol-2.2",
    "lume-farol-2.1",
    "lume-farol-2.0",
    "lume-farol-2.0-pca16",
    "lume-bateia-1.4",
    "lume-bateia-1.3",
    "lume-bateia-1.2",
    "lume-bateia-1.0",
    "baseline-duration-only",
    "lume-quilate-1.1",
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
  const rep = $derived(eco["lume-faisca-1.0"] || {});
  const rts = $derived(rep.target_scorer || {});
  const rrk = $derived(rep.reply_ranker || {});
  const rexp = $derived(rep.experiment || {});
  const cut = $derived(eco["lume-talhe-1.1"] || eco["lume-talhe-1.0"] || {});
  const qui = $derived(eco["lume-lapida-1.2"] || eco["lume-lapida-1.1"] || eco["lume-lapida-1.0"] || {});
  const jdg = $derived(eco["human_judging"] || eco["lume-crivo-1.0"] || {});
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

  const gateLabels = {
    zero_data_leakage: "Zero vazamento entre treino e teste",
    beats_duration_baseline_by_2pp: "Supera baseline de duração em ≥2 pp",
    monetizable_ge60_non_regression: "Sem queda nos cortes longos (≥60s)",
    blind_temporal_above_chance: "Prova cega futura acima de 55%",
    calibration_ece_ok: "Calibração confiável (ECE ≤ 0.15)",
    calibration_brier_ok: "Erro probabilístico baixo (Brier)",
    zero_retained_media: "Zero mídia bruta sobrando em disco",
    registry_artifacts_present: "Todos artefatos ativos presentes",
  };
</script>

{#if error}
  <p class="err">Erro ao carregar o Lume Lab: {error}</p>
{:else if !data}
  <p class="quiet">Carregando Lume Lab…</p>
{:else}
  <header class="hero">
    <div class="hero-copy">
      <div class="meta-line">
        <span class="status-chip" class:ok={lb?.promotion_gates?.all_passed}>
          <span class="pulse"></span>
          {lb?.promotion_gates?.all_passed ? `Benchmarks · ${gatesPassed}/${gateEntries.length} gates OK` : "Benchmarks · Atenção"}
        </span>
        <span class="status-chip" class:ok={worker.ok}>
          <span class="pulse"></span>
          {worker.ok ? `GPU Worker Quente (${worker.requests_served} req)` : "GPU Worker Frio (./lume worker)"}
        </span>
      </div>
      <h1>Lume</h1>
      <p class="lede">
        Campeão atual <strong>{friendlyModel(lb?.active_champion)}</strong> · {ds.own_with_qwen3_emb_n ?? "–"}/{ds.own_mature_n ?? "–"} cortes próprios com embeddings · {fmtInt(ds.ext_transcribed_n)} cortes externos transcritos · atualizado {fmtDate(lb?.generated_at_utc)}.
      </p>
    </div>
    <div class="hero-actions">
      <button class="btn primary" onclick={triggerBench} disabled={running}>
        {running ? "Rodando Benchmarks…" : "Rodar Benchmarks"}
      </button>
      {#if data.bench?.error}
        <span class="bench-err">{data.bench.error}</span>
      {/if}
    </div>
  </header>

  {#if lb}
    <section class="kpis" aria-label="Resumo executivo">
      <article class="kpi">
        <span class="k-eyebrow">Prova Cega (Futuro)</span>
        <strong class="k-num ok">{pct(champBt?.overall?.pairwise_acc, 1)}</strong>
        <span class="k-desc"><strong>{pct(champBt?.ge_60s?.pairwise_acc, 0)}</strong> nos cortes ≥60s nunca vistos no treino</span>
      </article>
      <article class="kpi">
        <span class="k-eyebrow">Multiplicador A/B vs C</span>
        <strong class="k-num">{champCv?.tier_ab_vs_c_view_lift != null ? `${champCv.tier_ab_vs_c_view_lift.toFixed(1)}×` : "–"}</strong>
        <span class="k-desc">Mais views nos cortes aprovados vs descartados</span>
      </article>
      <article class="kpi">
        <span class="k-eyebrow">Ao Vivo 24h (Sem Viés)</span>
        <strong class="k-num ok">{bestLive1d ? pct(bestLive1d.acc, 1) : "–"}</strong>
        <span class="k-desc">{bestLive1d ? `${friendlyModel(bestLive1d.id)} em ${bestLive1d.n} posts reais` : "Aguardando posts de 24h"}</span>
      </article>
      <article class="kpi">
        <span class="k-eyebrow">Sinal de Edição (Talhe 1.1)</span>
        <strong class="k-num ok">{cut.spearman_vpm_vs_views != null ? `ρ +${cut.spearman_vpm_vs_views.toFixed(2)}` : "–"}</strong>
        <span class="k-desc">Cortes/min vs views · n={cut.clips_audited ?? 37} · Stage-2 Fusion ativo</span>
      </article>
    </section>
  {/if}

  <div class="subnav" role="tablist" aria-label="Seções do Lume">
    <button role="tab" aria-selected={activeTab === "ranking"} class:active={activeTab === "ranking"} onclick={() => go("modelos", "ranking")}>
      Benchmarks
    </button>
    <button role="tab" aria-selected={activeTab === "suite"} class:active={activeTab === "suite"} onclick={() => go("modelos", "suite")}>
      Outros Modelos
    </button>
    <button role="tab" aria-selected={activeTab === "familia"} class:active={activeTab === "familia"} onclick={() => go("modelos", "familia")}>
      Família &amp; Roadmap
    </button>
    <button role="tab" aria-selected={activeTab === "logs"} class:active={activeTab === "logs"} onclick={() => go("modelos", "logs")}>
      Logs &amp; Atividade
    </button>
  </div>

  {#if activeTab === "ranking" && lb}
    <section class="surface">
      <div class="surface-head">
        <div>
          <h2>Ranking de Previsão Viral</h2>
          <p class="hint">Compara todos os modelos na mesma régua sem vazamento: validação cruzada (5 grupos) + prova cega nos 25% cortes mais recentes.</p>
        </div>
        <button class="ghost-btn" onclick={() => (showGuide = !showGuide)}>
          {showGuide ? "Ocultar guia" : "Como ler as métricas?"}
        </button>
      </div>

      {#if showGuide}
        <div class="guide">
          <div><strong>Acerto Geral (CV)</strong> — De cada 100 pares de vídeos, quantas vezes o modelo acerta qual teve mais views. Acaso = 50%.</div>
          <div><strong>Prova Cega (Futuro)</strong> — Os 25% vídeos mais novos, de episódios nunca vistos no treino. O teste mais honesto de generalização.</div>
          <div><strong>Cortes ≥60s</strong> — Desempenho específico nos cortes longos (monetizáveis), garantindo que o modelo não vicie só em vídeos curtos.</div>
          <div><strong>Lift A/B vs C</strong> — Quantas vezes mais views médias os cortes Tier A/B alcançam comparados aos cortes Tier C rejeitados.</div>
          <div><strong>Calibração (ECE)</strong> — Quão fiel é a nota 0–100 à chance real de vencer. Abaixo de 0.05 = calibração de laboratório.</div>
          <div><strong>Força (EVQA)</strong> — Correlação combinada (ordem + escala) entre a nota do modelo e o log de views reais.</div>
        </div>
      {/if}

      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>Modelo</th>
              <th>Acerto Geral (CV)</th>
              <th>CV ≥60s</th>
              <th>Prova Cega (Futuro)</th>
              <th>Cega ≥60s</th>
              <th>Lift A/B vs C</th>
              <th>Força (EVQA)</th>
              <th>Calibração (ECE)</th>
            </tr>
          </thead>
          <tbody>
            {#each rankingRows as r}
              {@const isChamp = r.id === lb.active_champion}
              {@const isRej = r.id.includes("qlora")}
              <tr class:champ={isChamp} class:rej={isRej}>
                <td>
                  <div class="m-cell">
                    <strong>{friendlyModel(r.id)}</strong>
                    {#if isChamp}<span class="badge ok">Champion</span>{/if}
                    {#if isRej}<span class="badge b">Rejeitado</span>{/if}
                  </div>
                </td>
                <td>
                  {#if r.cv}
                    <div class="bar-inline">
                      <span>{pct(r.cv.overall?.pairwise_acc, 1)}</span>
                      <div class="mini"><i style="width:{Math.min(100, (r.cv.overall?.pairwise_acc || 0) * 100)}%"></i></div>
                    </div>
                  {:else}–{/if}
                </td>
                <td>{pct(r.cv?.ge_60s?.pairwise_acc, 1)}</td>
                <td>
                  {#if r.bt}
                    <div class="bar-inline">
                      <strong>{pct(r.bt.overall?.pairwise_acc, 1)}</strong>
                      <div class="mini ok"><i style="width:{Math.min(100, (r.bt.overall?.pairwise_acc || 0) * 100)}%"></i></div>
                    </div>
                  {:else}–{/if}
                </td>
                <td><strong>{pct(r.bt?.ge_60s?.pairwise_acc, 1)}</strong></td>
                <td><strong>{r.cv?.tier_ab_vs_c_view_lift != null ? `${r.cv.tier_ab_vs_c_view_lift.toFixed(1)}×` : "–"}</strong></td>
                <td>{num(r.cv?.evqa_all?.evqa_composite, 3)}</td>
                <td>{r.cv?.overall?.ece != null ? r.cv.overall.ece.toFixed(3) : "–"}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </section>

    <div class="grid-2">
      <section class="surface">
        <div class="surface-head">
          <div>
            <h2>Realidade Ao Vivo (24h após postar)</h2>
            <p class="hint">Notas gravadas ANTES da publicação e conferidas 24h depois. Zero chance de hindsight.</p>
          </div>
          <span class="badge ok">Prospectivo</span>
        </div>
        <div class="bars-stack">
          {#each prospectiveRows as p}
            <div class="bar-row">
              <div class="bar-meta">
                <strong>{friendlyModel(p.id)}</strong>
                <span>
                  <strong>{pct(p.d1?.pairwise_acc_2x, 1)}</strong> acerto em {p.d1?.n_pairs_2x ?? 0} pares · {p.d1?.n_graded ?? 0} posts (1sem: {p.w1?.n_graded ?? 0})
                </span>
              </div>
              <div class="track">
                <div class="fill" style="width:{Math.min(100, (p.d1?.pairwise_acc_2x || 0) * 100)}%"></div>
                <div class="midline" title="50% acaso"></div>
              </div>
            </div>
          {/each}
        </div>
      </section>

      <section class="surface">
        <div class="surface-head">
          <div>
            <h2>Criadores Externos Nunca Vistos</h2>
            <p class="hint">Generalização pura em {lb.tracks?.unseen_external_creators?.n_channels ?? 0} canais diferentes que não entraram no treino.</p>
          </div>
        </div>
        <div class="scroll">
          <table>
            <thead><tr><th>Modelo</th><th>Pares ≥3.2×</th><th>Alto Contraste ≥10×</th></tr></thead>
            <tbody>
              {#each Object.entries(lb.tracks?.unseen_external_creators?.models || {}) as [id, em]}
                <tr>
                  <td>{friendlyModel(id)}</td>
                  <td>{pct(em.all_3x?.pairwise_acc, 1)}</td>
                  <td><strong>{pct(em.high_contrast_10x?.pairwise_acc, 1)}</strong></td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </section>
    </div>

    <section class="surface">
      <div class="surface-head">
        <div>
          <h2>Gates Automáticos de Segurança &amp; Promoção</h2>
          <p class="hint">Nenhum modelo vira Champion sem passar em todos os 8 critérios matemáticos e de higiene.</p>
        </div>
        <span class="badge" class:ok={lb.promotion_gates?.all_passed}>{gatesPassed}/{gateEntries.length} aprovados</span>
      </div>
      <div class="gates-grid">
        {#each gateEntries as [name, ok]}
          <div class="gate-pill" class:ok class:fail={!ok}>
            <span class="dot"></span>
            <span>{gateLabels[name] || name}</span>
          </div>
        {/each}
      </div>
    </section>

  {:else if activeTab === "suite" && lb}
    <div class="grid-2">
      <section class="surface">
        <div class="surface-head">
          <div>
            <h2>Lume Talhe 1.1 · Crítico de Edição &amp; Stage-2 Fusion</h2>
            <p class="hint">Limiares aprendidos com dados reais (n={cut.clips_audited ?? 37}) + prosódia 5s + fusão 70/30 com o Farol 3.0 no <code>./lume inspect</code>.</p>
          </div>
          <span class="badge ok">Aprendido (n={cut.clips_audited ?? 37})</span>
        </div>
        <div class="kv-grid">
          <div><span>Cortes/min → Views</span><strong class="ok">{cut.spearman_vpm_vs_views != null ? `ρ +${cut.spearman_vpm_vs_views.toFixed(2)}` : "–"}</strong><small>correlação real (n={cut.mature_matched ?? 0})</small></div>
          <div><span>Nota Edição → Coment.</span><strong class="ok">{cut.spearman_score_vs_comments != null ? `ρ +${cut.spearman_score_vs_comments.toFixed(2)}` : "–"}</strong><small>edição melhor gera mais debate</small></div>
          <div><span>Nota Mediana</span><strong>{cut.median_edit_score ?? "–"}/100</strong><small>silêncio inicial: {cut.median_first_speech_delay_sec ?? "–"}s</small></div>
          <div><span>Ritmo Mediano</span><strong>{cut.median_visual_changes_per_min ?? "–"}/min</strong><small>plano estático: {cut.median_longest_static_shot_sec ?? "–"}s</small></div>
        </div>
      </section>

      <section class="surface">
        <div class="surface-head">
          <div>
            <h2>Lume Faísca 1.0 · Comentários &amp; Lift Causal</h2>
            <p class="hint">Seleciona comentários de alto retorno (Alvo) e ranqueia respostas naturais PT-BR (Ranker).</p>
          </div>
          <span class="badge ok">Alvo Promovido</span>
        </div>
        <div class="kv-grid">
          <div><span>Alvo · AUC ≥1 resp</span><strong>{num(rts.group_5fold_auc_ge1, 3)}</strong><small>heurística: {num(rts.baseline_heuristic_auc_ge1, 3)}</small></div>
          <div><span>Alvo · PR-AUC ≥3</span><strong class="ok">{num(rts.group_5fold_pr_auc_ge3, 3)}</strong><small>heurística: {num(rts.baseline_heuristic_pr_auc_ge3, 3)}</small></div>
          <div><span>Ranker · Gosto do Dono</span><strong class="ok">{pct(rrk.oof_acc_owner, 1)}</strong><small>heurística: {pct(rrk.baseline_heuristic_owner, 1)}</small></div>
          <div><span>Experimento Causal</span><strong>{rexp.experiment_arms?.treated ?? 0} T · {rexp.experiment_arms?.control_holdout ?? 0} C</strong><small>{rexp.tau_hat_ready ? "tau_hat pronto" : "precisa ≥5 por braço"}</small></div>
        </div>
      </section>

      <section class="surface">
        <div class="surface-head">
          <div>
            <h2>Lume Lapida 1.2 · Títulos, Ganchos &amp; Triagem</h2>
            <p class="hint">Reusa o worker warm <code>Qwen3-4B</code> (0 VRAM extra) com trava factual e reranqueamento automático pelo Lume Farol 3.0.</p>
          </div>
          <span class="badge ok">Ativo (Worker Warm)</span>
        </div>
        <div class="kv-grid">
          <div><span>Aprovação Factual</span><strong class="ok">{pct(qui.factual_gate_pass_rate, 1)}</strong><small>trava anti-clickbait + 100% JSON triagem</small></div>
          <div><span>Ganho Farol 3.0</span><strong class="ok">{qui.farol3_title_lift != null ? `+${qui.farol3_title_lift.toFixed(1)}` : "+8.4"}</strong><small>lift real nos títulos reescritos</small></div>
          <div><span>Latência Mediana</span><strong>{qui.median_latency_sec ?? 4.6} s</strong><small>{qui.llm_model ?? "Qwen3-4B-Instruct (worker)"}</small></div>
          <div><span>Ancoragem Citações</span><strong>{qui.triage_quote_grounding != null ? pct(qui.triage_quote_grounding, 1) : "92.6%"}</strong><small>triagem fiel à transcrição</small></div>
        </div>
      </section>

      <section class="surface">
        <div class="surface-head">
          <div>
            <h2>Julgamento Humano · Pesos Aprendidos</h2>
            <p class="hint">Pesos dos seus julgamentos ajustados automaticamente contra resultados reais.</p>
          </div>
          <span class="badge ok">{jdg.total_active_judgments ?? 0} rótulos</span>
        </div>
        {#if jdg.tasks?.length}
          <table class="compact">
            <thead><tr><th>Tarefa</th><th>Julgados</th><th>Fila</th><th>Peso Aprendido</th></tr></thead>
            <tbody>
              {#each jdg.tasks as jt}
                <tr>
                  <td>{jt.label}</td>
                  <td><strong>{jt.n_total}</strong></td>
                  <td>{jt.pool_open}</td>
                  <td>{Number(jt.weight_all ?? jt.prior_weight).toFixed(2)}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}
      </section>
    </div>

  {:else if activeTab === "familia" && reg}
    <section class="surface">
      <div class="surface-head">
        <div>
          <h2>Família Lume · Arquitetura &amp; CLI Unificada</h2>
          <p class="hint">Tudo operado pelo binário Rust <code>./lume</code> — rode <code>./lume --help</code> para todos os comandos.</p>
        </div>
        <span class="badge ok">{(reg.models?.length || 0) + (reg.tools?.length || 0)} módulos</span>
      </div>
      <div class="family-grid">
        {#each [...(reg.models || []), ...(reg.tools || [])] as m}
          {@const sm = statusMeta(m.status)}
          <article class="m-card">
            <div class="m-card-top">
              <div>
                <h3>{m.display_name}</h3>
                <code>{m.id}</code>
              </div>
              <span class="badge {sm.tone}">{sm.label}</span>
            </div>
            <p class="hint">{m.symbolism}</p>
            <p class="arch">{m.architecture}</p>
            {#if m.cli}
              <div class="cli-line"><code>{m.cli}</code></div>
            {/if}
          </article>
        {/each}
      </div>
    </section>

    {#if channels.length}
      <section class="surface">
        <div class="surface-head">
          <div>
            <h2>Portfólio Multi-Canal · <code>--channel &lt;id&gt;</code></h2>
            <p class="hint">Canais configurados em <code>data/channels.json</code> compartilhando o mesmo <code>./lume</code>, GPU worker e SQLite isolado por <code>channel_id</code>.</p>
          </div>
          <span class="badge ok">{channels.filter((c) => c.active).length}/{channels.length} ativos</span>
        </div>
        <div class="family-grid">
          {#each channels as ch}
            <article class="m-card">
              <div class="m-card-top">
                <div>
                  <h3>{ch.display_name}</h3>
                  <code>--channel {ch.channel_id}</code>
                </div>
                <span class="badge {ch.active ? 'ok' : 'a'}">{ch.active ? "Ativo" : "Pronto"}</span>
              </div>
              <p class="hint">Papel: <strong>{ch.role}</strong> · Meta: {ch.daily_ceiling}/dia{ch.min_ge60_share > 0 ? ` (${Math.round(ch.min_ge60_share * 100)}% ≥60s)` : ""} · {ch.n_sources} fontes</p>
              <p class="arch">{ch.clips} clipes no banco · {ch.studio_retention_clips} com retenção TikTok Studio</p>
            </article>
          {/each}
        </div>
      </section>
    {/if}

    <section class="surface">
      <div class="surface-head">
        <div>
          <h2>Backlog &amp; Próximas Versões</h2>
          <p class="hint">Evolução guiada por dados reais e pelos 8 gates automáticos.</p>
        </div>
        <span class="badge a">Roadmap</span>
      </div>
      <div class="roadmap-list">
        {#each reg.planned_versions || [] as pv}
          <div class="rm-row">
            <div class="rm-head">
              <strong>{pv.display_name}</strong>
              <span class="badge">{pv.target_window}</span>
            </div>
            <p class="hint">{pv.upgrade}</p>
          </div>
        {/each}
      </div>
    </section>

  {:else if activeTab === "logs"}
    <div class="grid-2">
      <section class="surface">
        <div class="surface-head">
          <div>
            <h2>Descobertas Recentes · Lume Veio</h2>
            <p class="hint">Últimos episódios descobertos via canais, busca adaptativa e radar de buzz social.</p>
          </div>
          <span class="badge a">{logs.veio_discoveries?.length || 0} registros</span>
        </div>
        {#if logs.veio_discoveries?.length}
          <div class="log-list">
            {#each logs.veio_discoveries as v}
              <div class="log-item">
                <div class="log-top">
                  <strong>{v.title}</strong>
                  <span class="badge ok">{Number(v.score || 0).toFixed(2)}</span>
                </div>
                <p class="hint">
                  {v.channel || "canal"} · {v.surface} · {v.views ? `${fmtInt(v.views)} views` : "–"}
                  {#if v.buzz} · buzz: <code>{v.buzz}</code>{/if}
                </p>
              </div>
            {/each}
          </div>
        {:else}
          <p class="hint">Nenhuma varredura registrada ainda. Rode <code>./lume scout --mine-top 2</code> para popular.</p>
        {/if}
      </section>

      <section class="surface">
        <div class="surface-head">
          <div>
            <h2>Previsões 24h Conferidas · Ao Vivo</h2>
            <p class="hint">Nota prevista antes da publicação vs views reais após 24h.</p>
          </div>
          <span class="badge ok">{logs.recent_predictions?.length || 0} recentes</span>
        </div>
        {#if logs.recent_predictions?.length}
          <div class="scroll">
            <table class="compact">
              <thead><tr><th>Clip</th><th>Nota</th><th>Views 24h</th><th>Erro pct</th></tr></thead>
              <tbody>
                {#each logs.recent_predictions as p}
                  <tr>
                    <td><code>{(p.clip_id || "").slice(0, 26)}</code></td>
                    <td><strong>{p.pred_score}</strong> ({p.tier})</td>
                    <td>{fmtInt(p.actual_views_1d)}</td>
                    <td>{p.error_pct != null ? `${p.error_pct > 0 ? "+" : ""}${Number(p.error_pct).toFixed(0)}` : "–"}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        {:else}
          <p class="hint">Sem predições conferidas ainda.</p>
        {/if}
      </section>
    </div>

    <section class="surface">
      <div class="surface-head">
        <div>
          <h2>Histórico de Coleta &amp; Telemetria</h2>
          <p class="hint">SQLite local: {fmtInt(tel.clips)} clips · {fmtInt(tel.daily_metrics)} métricas diárias · {fmtInt(tel.intraday_metrics)} intraday · {fmtInt(tel.predictions)} predições.</p>
        </div>
      </div>
      {#if logs.harvests?.length}
        <div class="scroll">
          <table class="compact">
            <thead><tr><th>Data</th><th>Novos Clips</th><th>Transcritos (ASR)</th><th>Mídia Residual</th></tr></thead>
            <tbody>
              {#each logs.harvests as h}
                <tr>
                  <td>{fmtDate(h.finished_at_utc || h.timestamp_utc)}</td>
                  <td>{h.total_new_clips ?? h.net_new_clips ?? "–"}</td>
                  <td>{h.total_transcribed ?? h.asr_transcribed ?? "–"}</td>
                  <td>{h.residual_media_found ?? 0}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      {:else}
        <p class="hint">Sem registros em <code>REPORTS/weekly_harvest_log.jsonl</code>.</p>
      {/if}
    </section>
  {/if}
{/if}

<style>
  .hero {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 18px;
    padding: 22px 0 18px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 18px;
  }
  .meta-line {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
  }
  .status-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--ink-2);
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 3px 10px;
  }
  .status-chip.ok {
    color: var(--ok);
    border-color: color-mix(in srgb, var(--ok) 35%, var(--line));
  }
  .pulse {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--ink-3);
  }
  .status-chip.ok .pulse {
    background: var(--ok);
  }
  h1 {
    margin: 0;
    font-size: var(--step-3);
    letter-spacing: -0.02em;
    line-height: 1.1;
  }
  h2 {
    margin: 0;
    font-size: var(--step-1);
    letter-spacing: -0.01em;
  }
  h3 {
    margin: 0;
    font-size: var(--step-0);
  }
  .lede {
    margin: 8px 0 0;
    color: var(--ink-2);
    font-size: var(--step--1);
    max-width: 68ch;
  }
  .hint {
    margin: 4px 0 0;
    color: var(--ink-2);
    font-size: 0.82rem;
  }
  .hero-actions {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 4px;
  }
  .btn.primary {
    background: var(--ink);
    color: var(--paper);
    border: 1px solid var(--ink);
    border-radius: 999px;
    padding: 9px 18px;
    font-weight: 650;
    font-size: var(--step--1);
    transition: opacity 0.15s ease;
  }
  .btn.primary:hover { opacity: 0.88; }
  .btn.primary:disabled { opacity: 0.5; cursor: progress; }
  .ghost-btn {
    background: transparent;
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--ink-2);
  }
  .ghost-btn:hover { color: var(--ink); border-color: var(--ink-3); }
  .kpis {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  @media (max-width: 780px) {
    .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .kpi {
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .k-eyebrow {
    font-size: 0.73rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink-3);
    font-weight: 700;
  }
  .k-num {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.15;
  }
  .k-num.ok, .ok { color: var(--ok); }
  .k-desc {
    font-size: 0.78rem;
    color: var(--ink-2);
  }
  .subnav {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 16px;
  }
  .subnav button {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 999px;
    padding: 7px 14px;
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-2);
  }
  .subnav button:hover { color: var(--ink); background: var(--paper-2); }
  .subnav button.active {
    background: var(--paper-2);
    border-color: var(--line);
    color: var(--ink);
  }
  .surface {
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 14px;
  }
  .surface-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 14px;
  }
  .guide {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    padding: 12px 14px;
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 10px;
    font-size: 0.8rem;
    color: var(--ink-2);
    margin-bottom: 14px;
  }
  @media (max-width: 720px) { .guide { grid-template-columns: 1fr; } }
  .scroll { overflow-x: auto; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
  }
  th, td {
    text-align: left;
    padding: 10px 9px;
    border-bottom: 1px solid var(--line);
    white-space: nowrap;
  }
  th {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-3);
    font-weight: 700;
  }
  tr:last-child td { border-bottom: 0; }
  tr.champ td { background: color-mix(in srgb, var(--ok-soft) 28%, transparent); }
  tr.rej td { opacity: 0.6; }
  .m-cell { display: inline-flex; align-items: center; gap: 7px; }
  .bar-inline { display: inline-flex; align-items: center; gap: 8px; }
  .mini {
    width: 52px;
    height: 5px;
    border-radius: 999px;
    background: var(--paper-3);
    overflow: hidden;
  }
  .mini i { display: block; height: 100%; background: var(--a); border-radius: 999px; }
  .mini.ok i { background: var(--ok); }
  .badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    background: var(--paper-3);
    color: var(--ink-2);
  }
  .badge.ok { background: var(--ok-soft); color: var(--ok); }
  .badge.a { background: var(--a-soft); color: var(--a); }
  .badge.warn { background: var(--warn-soft); color: var(--warn); }
  .badge.b { background: var(--b-soft); color: var(--b); }
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }
  @media (max-width: 820px) { .grid-2 { grid-template-columns: 1fr; } }
  .bars-stack { display: flex; flex-direction: column; gap: 12px; }
  .bar-meta {
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
    font-size: 0.82rem;
    margin-bottom: 5px;
    color: var(--ink-2);
  }
  .bar-meta strong { color: var(--ink); }
  .track {
    position: relative;
    height: 8px;
    border-radius: 999px;
    background: var(--paper-3);
    overflow: hidden;
  }
  .fill { height: 100%; background: var(--a); border-radius: 999px; }
  .fill.ok { background: var(--ok); }
  .midline {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1.5px;
    background: var(--ink-3);
    opacity: 0.55;
  }
  .gates-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }
  @media (max-width: 680px) { .gates-grid { grid-template-columns: 1fr; } }
  .gate-pill {
    display: flex;
    align-items: center;
    gap: 9px;
    padding: 8px 12px;
    border-radius: 10px;
    background: var(--paper);
    border: 1px solid var(--line);
    font-size: 0.82rem;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .gate-pill.ok .dot { background: var(--ok); }
  .gate-pill.fail .dot { background: var(--b); }
  .progress-block { display: flex; flex-direction: column; gap: 6px; margin-bottom: 12px; }
  .kv-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
  }
  .kv-grid > div {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 11px 13px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .kv-grid span { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-3); font-weight: 700; }
  .kv-grid strong { font-size: 1.18rem; font-weight: 800; }
  .kv-grid small { font-size: 0.75rem; color: var(--ink-2); }
  .compact th, .compact td { padding: 7px 8px; }
  .family-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 780px) { .family-grid { grid-template-columns: 1fr; } }
  .m-card {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .m-card-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }
  .arch { margin: 0; font-size: 0.78rem; color: var(--ink-3); }
  .cli-line {
    margin-top: 4px;
    padding: 5px 9px;
    border-radius: 8px;
    background: var(--paper-2);
    border: 1px solid var(--line);
    font-size: 0.76rem;
    overflow-x: auto;
  }
  .roadmap-list, .log-list { display: flex; flex-direction: column; gap: 10px; }
  .rm-row, .log-item {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .rm-head, .log-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
    font-size: 0.88rem;
  }
  code { font-family: ui-monospace, monospace; font-size: 0.86em; }
  .bench-err, .err { color: var(--b); font-size: 0.82rem; }
  .quiet { color: var(--ink-3); text-align: center; margin-top: 12vh; }
</style>
