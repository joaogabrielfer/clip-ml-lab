<script>
  import { onMount } from "svelte";
  import { api } from "../../lib/api.js";

  let reg = $state(null);
  let tiers = $state(null);
  let error = $state("");

  const STATUS = {
    champion: "Campeão",
    active_fast_filter: "Filtro rápido ativo",
    legacy_baseline: "Legado",
    active_tie_breaker: "Desempate ativo",
    rejected_overfit: "Rejeitado (decorou o treino)",
    active_studio: "Estúdio ativo",
    active_post_edit_critic: "Crítico pós-edição ativo",
    draft_mode_human_review: "Rascunho com revisão humana",
    active_human_in_the_loop_tool: "Ferramenta ativa",
  };
  const METRIC = {
    group_5fold_cv: "CV 5 dobras",
    group_5fold_cv_ge60: "CV ≥60 s",
    blind_temporal_holdout: "Hold-out temporal cego",
    blind_temporal_ge60: "Hold-out cego ≥60 s",
    unseen_external: "Criadores nunca vistos",
    spearman_comments_oof: "ρ comentários (OOF)",
    train_acc: "Acerto no treino",
    factual_gate_pass_rate: "Passa no filtro factual",
    learned_from_n_clips: "Cortes aprendidos",
    graded_interventions: "Respostas avaliadas",
    tau_hat_24h_log_views: "Efeito τ̂ 24 h",
    judgments_logged: "Julgamentos",
  };
  const fmt = (k, v) => {
    if (v === null || v === undefined) return "ainda sem dado";
    if (typeof v !== "number") return String(v);
    if (k.startsWith("spearman") || k.startsWith("tau")) return v.toFixed(3);
    if (v > 0 && v <= 1) return `${(v * 100).toFixed(1)}%`;
    return v.toLocaleString("pt-BR");
  };

  onMount(async () => {
    try {
      const [r, s] = await Promise.all([api.registry(), api.lab("", "", 45, "")]);
      reg = r;
      tiers = s.tier_stats;
    } catch (e) {
      error = e.message;
    }
  });
</script>

{#if error}
  <p class="warn">{error}</p>
{:else if reg}
  <p class="lede">Família Prism, lida de <code>models/registry.json</code>. Todos os números vêm de validação agrupada por episódio, hold-out temporal cego e criadores que o modelo nunca viu.</p>
  <div class="scroll">
    <table>
      <thead><tr><th>Modelo</th><th>Papel</th><th>Situação</th><th>Validação</th></tr></thead>
      <tbody>
        {#each reg.models as m}
          <tr class:muted={m.status.startsWith("rejected") || m.status.startsWith("legacy")}>
            <td><strong>{m.display_name}</strong></td>
            <td class="role">{m.symbolism}</td>
            <td>{STATUS[m.status] || m.status}</td>
            <td class="metrics">
              {#each Object.entries(m.metrics || {}).slice(0, 4) as [k, v]}
                <span>{METRIC[k] || k} <strong>{fmt(k, v)}</strong></span>
              {/each}
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>

  {#if tiers}
    <h2>Prism Sieve 1.2 por faixa (fora da amostra)</h2>
    <p class="lede">Cortear a faixa C poupa trabalho de edição: ela concentra os cortes que quase nunca passam de mil views.</p>
    <table class="tiers">
      <thead><tr><th>Faixa</th><th>Cortes</th><th>Views (média)</th><th>Views (mediana)</th><th>Comentários (média)</th><th>Passou de mil</th></tr></thead>
      <tbody>
        {#each Object.entries(tiers) as [t, v]}
          <tr>
            <td><strong>{t}</strong></td>
            <td>{v.n_clips}</td>
            <td>{v.mean_views.toLocaleString("pt-BR")}</td>
            <td>{v.median_views.toLocaleString("pt-BR")}</td>
            <td>{v.mean_comments}</td>
            <td>{(v.hit_rate_ge_1k * 100).toFixed(1)}%</td>
          </tr>
        {/each}
      </tbody>
    </table>
  {/if}

  <h2>Próximas versões</h2>
  <ul class="planned">
    {#each reg.planned_versions as p}
      <li><strong>{p.display_name}</strong> <span class="when">{p.target_window}</span><br /><span class="up">{p.upgrade}</span></li>
    {/each}
  </ul>
{:else}
  <p class="lede">Carregando…</p>
{/if}

<style>
  .lede {
    color: var(--ink-2);
    max-width: 72ch;
  }
  h2 {
    font-size: var(--step-1);
    margin: 30px 0 4px;
  }
  .scroll {
    overflow-x: auto;
  }
  table {
    border-collapse: collapse;
    width: 100%;
    font-size: var(--step--1);
  }
  th,
  td {
    text-align: left;
    padding: 9px 12px 9px 0;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }
  th {
    color: var(--ink-2);
    font-weight: 600;
  }
  .role {
    color: var(--ink-2);
    max-width: 34ch;
  }
  .metrics {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 15rem;
  }
  .muted td {
    color: var(--ink-3);
  }
  .tiers {
    max-width: 760px;
  }
  .planned {
    padding-left: 1.1em;
    max-width: 80ch;
  }
  .planned li {
    margin-bottom: 10px;
  }
  .when {
    color: var(--ink-3);
    font-size: var(--step--1);
    margin-left: 6px;
  }
  .up {
    color: var(--ink-2);
    font-size: var(--step--1);
  }
  .warn {
    color: var(--warn);
  }
  code {
    font-family: ui-monospace, monospace;
    font-size: 0.85em;
  }
</style>
