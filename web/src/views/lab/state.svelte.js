// Shared Bancada state (analyzer inputs are reused by the title comparator).
export const lab = $state({
  title: "",
  transcript: "",
  duration: 45,
  subtitles: "",
  subName: "",
  video: null, // { name, duration, width, height, silence }
  result: null,
  busy: false,
  error: "",
});

// Synthetic presets (invented examples, as in the original Phase 1 demo).
export const PRESETS = {
  pop: {
    label: "Gancho de cultura pop",
    title: "GOKU? VEGETA? POR QUE A BULMA ERA A MELHOR DO DRAGON BALL Z",
    duration: 26.4,
    transcript:
      "No Dragon Ball Z eu gostava muito de uma personagem que ninguém escolhe, mas pra mim era a melhor de todas: a Bulma! Porque ela era a personagem inteligente da história, tinha tecnologia, bolava os planos e organizava tudo enquanto os caras só queriam sair no soco.",
  },
  debate: {
    label: "Debate concreto",
    title: "27,5% DE IMPOSTO NO SALÁRIO VS 0% NOS DIVIDENDOS?",
    duration: 48,
    transcript:
      "Um trabalhador que recebe participação nos lucros paga 27,5% de imposto na fonte. Já quem recebe lucros e dividendos das maiores empresas paga zero. Pergunta simples: se os balanços mostram recorde atrás de recorde, por que só a conta de quem trabalha fecha no vermelho?",
  },
  jargon: {
    label: "Armadilha do jargão",
    title: "ENTENDA A EMENDA DO ARCABOUÇO FISCAL E O SUPERÁVIT PRIMÁRIO",
    duration: 74,
    transcript:
      "Então, veja bem, precisamos analisar a desvinculação orçamentária prevista na lei complementar que altera a alíquota tributária do PLP no plenário do Congresso, considerando a meta de superávit primário e o ajuste fiscal macroeconômico definido pelo relator.",
  },
  story: {
    label: "História do dia a dia",
    title: "VOCÊ QUER SER EMPREENDEDOR OU SÓ NÃO AGUENTA MAIS PATRÃO?",
    duration: 42,
    transcript:
      "A maioria dos trabalhadores que quer abrir negócio próprio não acorda sonhando com planilha. A pessoa só quer parar de levar bronca por ir ao banheiro, pegar ônibus lotado duas horas por dia e trabalhar no sábado ganhando o mesmo salário.",
  },
};

export const FEATURE_LABELS = {
  avg_word_len: "Tamanho médio das palavras",
  dry_jargon_hits: "Jargão técnico seco",
  pop_culture_hits: "Cultura pop",
  first_5s_word_count: "Palavras nos 5 s iniciais",
  has_question_first_5s: "Pergunta nos 5 s iniciais",
  starts_with_filler: "Começa com muleta verbal",
  has_number_first_5s: "Número nos 5 s iniciais",
  has_money_ref: "Menção a dinheiro",
  opinion_stance_hits: "Tomada de posição",
  binary_debate_marker: "Debate binário (A ou B?)",
  comment_spark_proxy: "Faísca de comentário",
  duration_sec: "Duração",
};
