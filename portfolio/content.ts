export interface Project {
  id: string;
  discipline: string;
  title: string;
  question: string;
  approach: string;
  finding: string;
  limitation: string;
  href: string;
  action: string;
  image?: string;
  alt?: string;
  caption: string;
  source: string;
}

export const projects: Project[] = [
  {
    id: "sunspots",
    discipline: "Time series",
    title: "Forecasting the quiet Sun",
    question:
      "How much can three years of observations tell us about the next year of solar activity?",
    approach:
      "Compare 121 ARIMA configurations on monthly sunspot counts. Select on 2018, then test the fixed model order on 2019.",
    finding: "ARIMA(1,1,0) reached a 2019 test RMSE of 3.88 sunspots.",
    limitation:
      "That score belongs to the one-year test. The separate two-year outlook produces widening intervals and impossible negative counts.",
    href: "projects/sunspot-forecast.md",
    action: "Read the forecast study",
    caption: "60 observed months. A separate 24-month outlook. Uncertainty left visible.",
    source: "interactive/sunspots/data.js",
  },
  {
    id: "eeye",
    discipline: "Deep learning / capstone",
    title: "E-Eye: testing an optical prior",
    question: "Does a programmed brightness cue improve a CNN–MLP's refractive-error estimates?",
    approach:
      "Compare programmed weights with matched controls, separate source-image groups, and inspect errors across simulated refractive targets.",
    finding:
      "The grouped F7 comparison found no consistent advantage over a matched random branch.",
    limitation:
      "The targets are simulated. Fourteen source bases and unknown participant linkage limit generalization; these are not clinical accuracy results.",
    href: "final-project/eeye-case-study.md",
    action: "Read the capstone",
    image: "final-project/research/figures/models.svg",
    alt: "Saved E-Eye model comparison: mean absolute error in diopters and percentage within 0.50 diopters on the historical split.",
    caption:
      "Historical test results on 416 simulated sequences from two bases. The full report separates these from grouped experiments.",
    source: "final-project/research/RESULTS_SUMMARY.md",
  },
  {
    id: "senate",
    discipline: "Machine learning / public policy",
    title: "The Life of a Bill",
    question: "Which historical signals help explain a Philippine Senate bill's progress?",
    approach:
      "Work with 7,352 cleaned records from the 15th–18th Congresses. Combine structured features and subject-text TF-IDF in an XGBoost classifier.",
    finding:
      "Class imbalance is the central challenge: the project reports 92.8% of bills at First Reading.",
    limitation:
      "The deployable model uses a balanced sample and a stratified holdout, not a future-Congress test. Historical associations are not causal explanations.",
    href: "projects/01_life_of_a_bill.md",
    action: "Read the Senate study",
    image: "assets/portfolio/senate-status.svg",
    alt: "Reported historical bill distribution: First Reading 92.8 percent, Second Reading 2.75 percent, Approved 4.45 percent.",
    caption:
      "Historical status shares reported in the project README. These are dataset proportions, not prediction scores.",
    source: "https://github.com/Kent0625/ML_FINAL_PROJECT",
  },
  {
    id: "smarttrip",
    discipline: "Applied AI / local travel",
    title: "SmartTripCDO",
    question: "Can a small, curated local catalogue make a travel assistant more grounded?",
    approach:
      "Extract a request into constraints, filter 47 named attractions with Pandas, and give the remaining records to Gemini 2.5 Flash.",
    finding: "Budget and interest filters narrow the context before itinerary generation.",
    limitation:
      "Total trip cost, duration, and geographic grouping are prompt instructions. The inspected code does not guarantee them or a zero hallucination rate.",
    href: "projects/03_smartrip_cdo.md",
    action: "Explore the architecture",
    caption:
      "A map of the implemented pipeline. Generation remains probabilistic after deterministic filtering.",
    source: "https://github.com/Kent0625/smartrip_cdo/blob/main/src/rag_pipeline.py",
  },
  {
    id: "weights",
    discipline: "Research experiment",
    title: "A head start, written in weights",
    question: "Can an LLM-authored initialization help a tiny classifier before training begins?",
    approach:
      "Compare He, Xavier, and one fixed programmed candidate in a 446-parameter network on two Fashion-MNIST classes, across three seeds.",
    finding:
      "The programmed model starts at 88.90% validation accuracy and reaches 97.20% after ten epochs.",
    limitation:
      "One candidate, one split, and two classes. The final figure is a validation mean, not test accuracy or evidence of a general advantage.",
    href: "projects/05_weight_space_programming.md",
    action: "Read the experiment",
    image: "experiments/weight_space_programming/results/figure_2_accuracy.png",
    alt: "Saved training and validation accuracy curves for He, Xavier, and LLM-written initialization over ten epochs, with sample standard deviation bands across three seeds.",
    caption:
      "Ordinary training closes most of the initial gap. Bands show sample standard deviation, not confidence intervals.",
    source: "experiments/weight_space_programming/results/summary.csv",
  },
];

export const profile = {
  name: "Kent John U. Macalam",
  description:
    "Fourth-year BS Data Science student at USTP. I work with time series, machine learning, and applied AI—and document what the evidence can actually support.",
  github: "https://github.com/Kent0625",
  linkedin: "https://www.linkedin.com/in/kent-john-macalam-4229a52b3/",
  vercel: "https://portfolio-two-black-84.vercel.app/",
  resume:
    "https://raw.githubusercontent.com/Kent0625/My_DS_Portfolio/main/assets/documents/Kent_John_Macalam_RESUME.pdf",
};
