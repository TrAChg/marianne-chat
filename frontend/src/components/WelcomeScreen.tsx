interface StarterPrompt {
  title: string;
  subtitle: string;
  prompt: string;
}

const STARTER_PROMPTS: StarterPrompt[] = [
  {
    title: "Note de synthèse structurée",
    subtitle: "Rédaction institutionnelle et plan clair",
    prompt:
      "Rédige une note de synthèse concise sur les enjeux de l'intelligence artificielle générative dans les services publics en France (opportunités, souveraineté, risques).",
  },
  {
    title: "Architecture Python & FastAPI",
    subtitle: "Code propre, asynchrone et testable",
    prompt:
      "Propose une architecture Python FastAPI asynchrone propre pour un service de streaming SSE avec limitation de débit par fenêtre glissante et repli automatique de modèle.",
  },
  {
    title: "Tableau comparatif & LaTeX",
    subtitle: "Formules mathématiques et synthèse visuelle",
    prompt:
      "Compare l'attention quadratique classique et la FlashAttention dans un tableau Markdown, en rappelant la formule LaTeX de l'attention pondérée par produit scalaire.",
  },
  {
    title: "Analyse de PDF ou d'image",
    subtitle: "Synthèse multimodale et extraction de points clés",
    prompt:
      "Explique-moi comment structurer une grille d'analyse documentaire rigoureuse pour synthétiser un rapport PDF de 30 pages en 5 points décisionnels.",
  },
];

interface WelcomeScreenProps {
  onSelectPrompt: (prompt: string) => void;
}

export function WelcomeScreen({ onSelectPrompt }: WelcomeScreenProps) {
  return (
    <section
      aria-label="Accueil Marianne Chat"
      className="mx-auto flex w-full max-w-[760px] flex-1 flex-col justify-center px-4 sm:px-6 py-12"
    >
      <div className="mb-10">
        <div className="mb-4 h-[3px] w-8 bg-[#000000]" aria-hidden="true" />
        <h1 className="m-0 text-3xl sm:text-4xl font-bold tracking-tight text-[#000000]">
          Marianne Chat
        </h1>
        <p className="mt-3 max-w-xl text-sm sm:text-[0.96875rem] leading-relaxed text-[#555555]">
          Assistant conversationnel monochrome sans compte, propulsé par Google AI Studio avec
          bascule automatique multi-modèles et analyse multimodale.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {STARTER_PROMPTS.map((item) => (
          <button
            key={item.title}
            type="button"
            onClick={() => onSelectPrompt(item.prompt)}
            className="flex flex-col items-start rounded-[2px] bg-[#F6F6F6] p-4 text-left hover:bg-[#EEEEEE] transition-colors cursor-pointer"
          >
            <span className="text-sm font-bold text-[#161616]">{item.title}</span>
            <span className="mt-1 text-xs leading-relaxed text-[#555555]">{item.subtitle}</span>
          </button>
        ))}
      </div>
    </section>
  );
}
