// Build docs/presentation/GreenMission_AI.pptx from deck_data.json (all figures computed).
// Usage:  node docs/presentation/build_deck.js   (needs pptxgenjs)
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));

const THEME = {
  name: "GreenMission",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "102A26", lt1: "FFFFFF", dk2: "075245", lt2: "EEF5F2",
    accent1: "0E7C66", accent2: "C9A227", accent3: "5FC8AE", accent4: "B3402F",
    accent5: "257DE0", accent6: "5A7470", hlink: "0E7C66", folHlink: "075245",
  },
};
const HEX = THEME.colors;
const fmt = (x, d = 1) => Number(x).toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.title = "GreenMission AI — MindShift 3.0";
pres.author = "Équipe GreenMission AI";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 11.7, h: 1.4,
      fontFace: THEME.headFontFace, fontSize: 48, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.9, w: 11.0, h: 1.6,
      fontSize: 20, color: C.accent3, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  slideNumber: { x: 12.4, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: HEX.accent6 },
  objects: [
    { text: { text: "GreenMission AI · MindShift 3.0", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: HEX.accent6, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.9,
      fontFace: THEME.headFontFace, fontSize: 32, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
  ],
});

let n = 0;
function content(section, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  n += 1;
  return s;
}
function card(s, x, y, w, h, opts = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12,
    fill: { color: opts.fill || HEX.lt2 }, line: { color: opts.fill || HEX.lt2 },
    objectName: opts.name || "card" });
}
function stat(s, x, y, w, big, label, color) {
  s.addText(big, { x, y, w, h: 0.95, fontFace: THEME.headFontFace, fontSize: 44, bold: true,
    color: color || C.accent1, margin: 0, isTextBox: true, valign: "bottom" });
  s.addText(label, { x, y: y + 1.0, w, h: 0.75, fontSize: 14, color: C.text1, margin: 0,
    isTextBox: true, valign: "top" });
}
const axis = { catAxisLabelColor: HEX.accent6, valAxisLabelColor: HEX.accent6,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 12, dataLabelColor: HEX.dk1,
  valGridLine: { color: "DDE7E3", size: 0.5 }, catGridLine: { style: "none" },
  titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.dk1 };

const B1 = D.c30[0], A3 = D.c30[2];
const red = A3["Réduction énergie vs B1 (%)"];

// 1 — Title -----------------------------------------------------------------
pres.addSection({ title: "Ouverture" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Ouverture" });
  s.addText("GreenMission AI", { placeholder: "title" });
  s.addText("Quel LLM, pour quelle tâche, sous quelles contraintes ?\nUn moteur d'optimisation exact et explicable pour des workflows d'IA plus sobres",
    { placeholder: "body" });
  s.addText(`MindShift 3.0 · Données : master_environmental_dataset.csv (snapshot ${D.snapshot})`,
    { x: 0.8, y: 6.5, w: 11, h: 0.4, fontSize: 14, color: C.background2, margin: 0, isTextBox: true });
  s.addNotes("Ouverture. Message central : on ne cherche pas l'IA la plus puissante, mais la bonne IA pour chaque tâche.");
}

// 2 — Problem ---------------------------------------------------------------
pres.addSection({ title: "Problème" });
{
  const s = content("Problème", `Le même travail peut coûter ${Math.round(D.energy_1000.ratio)} fois plus d'énergie`,
    "Chiffres du snapshot de référence, requête de 1000 tokens de sortie.");
  const e = D.energy_1000;
  card(s, 0.6, 1.6, 3.9, 2.6); stat(s, 0.9, 1.8, 3.4, `${fmt(e.min, 2)} Wh`, `${e.min_model} — requête de 1000 tokens`, C.accent1);
  card(s, 4.7, 1.6, 3.9, 2.6); stat(s, 5.0, 1.8, 3.4, `${fmt(e.max, 1)} Wh`, `${e.max_model} — même longueur`, C.accent4);
  card(s, 8.8, 1.6, 3.9, 2.6, { fill: HEX.dk2 });
  s.addText(`× ${Math.round(e.ratio)}`, { x: 9.1, y: 1.8, w: 3.4, h: 0.95, fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.accent3, margin: 0, isTextBox: true, valign: "bottom" });
  s.addText(`d'écart d'énergie par requête entre les ${D.n_models} modèles du snapshot`, { x: 9.1, y: 2.8, w: 3.4, h: 0.75, fontSize: 14, color: C.background1, margin: 0, isTextBox: true });
  s.addText([
    { text: "Les plateformes multi-agents enchaînent des dizaines d'appels LLM par dossier.", options: { bullet: true, breakLine: true } },
    { text: "Par défaut, tout part vers le modèle le plus puissant — même une note administrative.", options: { bullet: true, breakLine: true } },
    { text: "Le choix doit pourtant respecter qualité, délais, dépendances et budgets : un problème combinatoire.", options: { bullet: true } },
  ], { x: 0.6, y: 4.6, w: 12.1, h: 2.0, fontSize: 18, color: C.text1, paraSpaceAfter: 8, isTextBox: true, margin: 0 });
}

// 3 — Users & use case --------------------------------------------------------
{
  const s = content("Problème", "Pour les équipes qui orchestrent des agents IA",
    "Cas d'usage : NovaDocs, scénario fictif de traitement d'un dossier client par 10 agents.");
  const cols = [
    ["Équipes plateforme IA", "Affecter automatiquement chaque appel d'agent au modèle sobre qui suffit."],
    ["Responsables RSE", "Fixer un budget énergie / carbone / eau et voir ce qu'il coûte en qualité."],
    ["Décideurs", "Comparer stratégies écologique, qualité, performance — avec des preuves."],
  ];
  cols.forEach(([h, t], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.6, 3.9, 2.4);
    s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.85, w: 0.55, h: 0.55, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 }, objectName: "pastille" });
    s.addText(String(i + 1), { x: x + 0.3, y: 1.85, w: 0.55, h: 0.55, align: "center", valign: "middle", fontSize: 18, bold: true, color: C.background1, margin: 0, isTextBox: true });
    s.addText(h, { x: x + 1.0, y: 1.75, w: 2.8, h: 0.75, fontSize: 16, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
    s.addText(t, { x: x + 0.3, y: 2.6, w: 3.3, h: 1.3, fontSize: 15, color: C.text1, margin: 0, isTextBox: true, valign: "top" });
  });
  s.addText("Démonstration : NovaDocs (scénario fictif) — 10 tâches dépendantes, 4 obligatoires, délais de 120 à 700 s, budget de 30 Wh, 2 exécutions simultanées. Les tâches sont synthétiques ; tous les chiffres des LLM viennent du dataset.",
    { x: 0.6, y: 4.4, w: 12.1, h: 1.2, fontSize: 16, italic: true, color: C.text2, margin: 0, isTextBox: true });
}

// 4 — Data ------------------------------------------------------------------
pres.addSection({ title: "Solution" });
{
  const s = content("Solution", "Des données vérifiées, jamais complétées à l'aveugle",
    "Identités physiques vérifiées à 1e-7 près ; estimateur validé sur catégorie masquée.");
  const ds = D.dataset;
  const facts = [
    [`${ds.rows.toLocaleString("fr-FR")}`, `lignes · ${ds.snapshots} snapshots, un seul utilisé à la fois`],
    [`${D.n_models}`, `modèles au snapshot ${D.snapshot}`],
    ["0", "valeur manquante remplacée par zéro"],
  ];
  facts.forEach(([b, l], i) => { const x = 0.6 + i * 4.1; card(s, x, 1.6, 3.9, 2.0); stat(s, x + 0.3, 1.7, 3.4, b, l); });
  const lin = D.interp.find(r => r.Estimateur.startsWith("Interpolation") && r.Grandeur === "Énergie");
  const phy = D.interp.find(r => r.Estimateur.startsWith("Modèle") && r.Grandeur === "Énergie");
  s.addText([
    { text: "Carbone = énergie × CIF ; eau = énergie × WUE (site / PUE + source) — vérifié sur toutes les lignes.", options: { bullet: true, breakLine: true } },
    { text: `Entre deux longueurs publiées : modèle physique calibré, ${fmt(phy["MAPE (%)"])} % d'erreur absolue moyenne sur catégorie masquée (linéaire : ${fmt(lin["MAPE (%)"])} %, n = ${phy.n}).`, options: { bullet: true, breakLine: true } },
    { text: "Hors de l'intervalle publié d'un modèle : modèle refusé, pas d'extrapolation silencieuse.", options: { bullet: true, breakLine: true } },
    { text: "Qualité = benchmarks publiés par famille de tâches ; familles sans benchmark dédié signalées « proxy ».", options: { bullet: true } },
  ], { x: 0.6, y: 4.0, w: 12.1, h: 2.7, fontSize: 17, color: C.text1, paraSpaceAfter: 8, margin: 0, isTextBox: true });
}

// 5 — Architecture ------------------------------------------------------------
{
  const s = content("Solution", "Un moteur exact, puis un audit indépendant",
    "MILP d'affectation (SciPy/HiGHS) + MILP d'ordonnancement indexé dans le temps + coupes de Benders logiques.");
  const steps = [
    ["Dataset", "1 snapshot\nnettoyé"],
    ["Modèles", "Impact · durée\n· capacité"],
    ["MILP affectation", "Budgets, qualité,\ndépendances"],
    ["Ordonnancement", "Délais, parallélisme\n(MILP exact)"],
    ["Audit", "9 familles de\ncontraintes"],
  ];
  steps.forEach(([h, t], i) => {
    const x = 0.6 + i * 2.5;
    card(s, x, 1.8, 2.15, 2.1, { fill: i === 2 || i === 3 ? HEX.accent1 : HEX.lt2 });
    const col = i === 2 || i === 3 ? C.background1 : C.text1;
    s.addText(h, { x: x + 0.15, y: 1.95, w: 1.85, h: 0.6, fontSize: 17, bold: true, color: col, margin: 0, isTextBox: true, align: "center" });
    s.addText(t, { x: x + 0.15, y: 2.6, w: 1.85, h: 1.1, fontSize: 14, color: col, margin: 0, isTextBox: true, align: "center" });
    if (i < steps.length - 1) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.18, y: 2.65, w: 0.3, h: 0.4, fill: { color: HEX.accent2 }, line: { color: HEX.accent2 }, objectName: "flèche" });
  });
  s.addText([
    { text: "Étape 0 : exécuter le maximum de travail pondéré (critique 27, haute 9, normale 3, basse 1) — « tout reporter » n'est jamais une solution.", options: { bullet: true, breakLine: true } },
    { text: "Objectifs normalisés : jamais de Wh + g + mL additionnés ; modes unique, pondéré, lexicographique ; front de Pareto vérifié.", options: { bullet: true, breakLine: true } },
    { text: "Mode robuste µ + kσ (écarts-types publiés) ; ré-optimisation dynamique sans toucher aux tâches démarrées.", options: { bullet: true } },
  ], { x: 0.6, y: 4.3, w: 12.1, h: 2.4, fontSize: 17, color: C.text1, paraSpaceAfter: 8, margin: 0, isTextBox: true });
}

// 6 — Results budget 30 -------------------------------------------------------
pres.addSection({ title: "Résultats" });
{
  const s = content("Résultats", `${fmt(red)} % d'énergie en moins, à tâches identiques`,
    "Scénario NovaDocs, budget 30 Wh. Always Powerful viole le budget ; le plan optimal le respecte.");
  const rows = D.c30.slice(0, 4);
  s.addChart(pres.charts.BAR, [{ name: "Énergie (Wh)", labels: rows.map(r => r.Approche.replace(/ \(k = 1\)/, "")), values: rows.map(r => r["Énergie (Wh)"]) }], {
    x: 0.6, y: 1.5, w: 7.4, h: 5.2, barDir: "bar", chartColors: [HEX.accent6, HEX.accent2, HEX.accent1, HEX.accent3],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", showLegend: false,
    showTitle: true, title: "Énergie totale du workflow (Wh)", catAxisOrientation: "maxMin", ...axis,
  });
  card(s, 8.3, 1.5, 4.4, 2.4); stat(s, 8.6, 1.6, 3.9, `${fmt(B1["Énergie (Wh)"], 0)} → ${fmt(A3["Énergie (Wh)"], 0)} Wh`, `Always Powerful (${D.c30[0]["Méthode"].match(/\((.*)\)/)[1]}) → plan optimal, 10 tâches sur 10`);
  card(s, 8.3, 4.2, 4.4, 2.5);
  s.addText([
    { text: `Carbone : −${fmt(A3["Réduction carbone vs B1 (%)"])} %`, options: { bullet: true, breakLine: true } },
    { text: `Eau : −${fmt(A3["Réduction eau vs B1 (%)"])} %`, options: { bullet: true, breakLine: true } },
    { text: `Temps total : ${fmt(B1["Makespan (s)"], 0)} s → ${fmt(A3["Makespan (s)"], 0)} s`, options: { bullet: true, breakLine: true } },
    { text: `Capacité pondérée : ${fmt(B1["Capacité pondérée (proxy)"])} → ${fmt(A3["Capacité pondérée (proxy)"])} (seuils respectés)`, options: { bullet: true } },
  ], { x: 8.55, y: 4.35, w: 4.0, h: 2.2, fontSize: 15, color: C.text1, paraSpaceAfter: 6, margin: 0, isTextBox: true });
}

// 7 — Tight budget ------------------------------------------------------------
{
  const s = content("Résultats", "Quand le budget se resserre, le glouton échoue",
    "Budget 12 Wh. Le glouton (meilleur modèle par tâche, sans vision globale) dépasse le budget. Le MILP reporte les tâches les moins prioritaires.");
  const g = D.c12[1], m = D.c12[2];
  const hdr = ["", "Glouton", "Optimisation globale"].map((t, i) => ({ text: t, options: { bold: true, color: i ? HEX.lt1 : HEX.dk1, fill: { color: i ? HEX.accent1 : HEX.lt1 } } }));
  const rowsT = [
    ["Énergie", `${fmt(g["Énergie (Wh)"], 2)} Wh`, `${fmt(m["Énergie (Wh)"], 2)} Wh`],
    ["Budget 12 Wh", "dépassé", "respecté"],
    ["Tâches exécutées", `${g["Tâches exécutées"]} / 10`, `${m["Tâches exécutées"]} / 10`],
    ["Tâches obligatoires", "toutes", "toutes"],
    ["Contraintes respectées", g["Contraintes respectées"], m["Contraintes respectées"]],
  ];
  s.addTable([hdr, ...rowsT.map(r => r.map((t, i) => ({ text: String(t), options: { bold: i === 0, color: HEX.dk1, fill: { color: i === 0 ? HEX.lt1 : HEX.lt2 } } })))],
    { x: 0.6, y: 1.6, w: 7.4, colW: [2.6, 2.4, 2.4], fontSize: 16, rowH: 0.55, border: { type: "solid", pt: 1, color: "FFFFFF" }, valign: "middle" });
  card(s, 8.3, 1.6, 4.4, 3.4, { fill: HEX.dk2 });
  s.addText("Reportées, par ordre de priorité", { x: 8.6, y: 1.8, w: 3.9, h: 0.5, fontSize: 16, bold: true, color: C.background1, margin: 0, isTextBox: true });
  s.addText(D.deferred_12.map((r, i, a) => ({ text: `${r.ID} — ${r["Tâche"]} (${r["Priorité"]})`, options: { bullet: true, breakLine: i < a.length - 1 } })),
    { x: 8.6, y: 2.4, w: 3.9, h: 2.4, fontSize: 15, color: C.background1, paraSpaceAfter: 6, margin: 0, isTextBox: true });
  s.addText("Honnêteté : sans contrainte globale active (budget 30 Wh), le glouton atteint le même optimum. L'apport de l'optimisation globale apparaît quand budgets, délais, parallélisme et dépendances se combinent — et le reporté est décalé, pas économisé.",
    { x: 0.6, y: 5.3, w: 12.1, h: 1.3, fontSize: 15, italic: true, color: C.text2, margin: 0, isTextBox: true });
}

// 8 — Pareto -----------------------------------------------------------------
{
  const s = content("Résultats", "Chaque Wh supplémentaire achète de la capacité",
    "Front de Pareto énergie / capacité pondérée, stratégies nommées + balayage epsilon-contrainte, non-domination vérifiée.");
  const pts = D.pareto_front.slice().sort((a, b) => a["Énergie (Wh)"] - b["Énergie (Wh)"]);
  s.addChart(pres.charts.SCATTER, [
    { name: "x", values: pts.map(p => p["Énergie (Wh)"]) },
    { name: "Front de Pareto", values: pts.map(p => p["Capacité pondérée"]) },
  ], { x: 0.6, y: 1.5, w: 7.6, h: 5.2, chartColors: [HEX.accent1], lineSize: 0, lineDataSymbolSize: 10,
       showLegend: false, showTitle: true, title: "Capacité pondérée selon l'énergie (Wh)",
       valAxisTitle: "Capacité pondérée", showValAxisTitle: true, catAxisTitle: "Énergie (Wh)", showCatAxisTitle: true,
       valAxisMinVal: 54, ...axis });
  const eco = pts[0], q = pts.find(p => p["Stratégie"] === "Orientée qualité") || pts[pts.length - 1];
  card(s, 8.5, 1.5, 4.2, 5.2);
  s.addText([
    { text: "Écologique", options: { bold: true, breakLine: true } },
    { text: `${fmt(eco["Énergie (Wh)"], 1)} Wh · capacité ${fmt(eco["Capacité pondérée"])}`, options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Orientée qualité", options: { bold: true, breakLine: true } },
    { text: `${fmt(q["Énergie (Wh)"], 1)} Wh · capacité ${fmt(q["Capacité pondérée"])}`, options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: `${pts.length} solutions non dominées (énergie, capacité, temps total), vérifiées deux à deux.`, options: {} },
  ], { x: 8.8, y: 1.8, w: 3.7, h: 4.6, fontSize: 16, color: C.text1, margin: 0, isTextBox: true, valign: "top" });
}

// 9 — Dynamic -----------------------------------------------------------------
{
  const s = content("Résultats", "Le plan s'adapte sans toucher au travail démarré",
    "Événements du scénario rejoués par le simulateur ; audit OK après chaque ré-optimisation.");
  const ev = D.dynamic.slice(1);
  ev.forEach((e, i) => {
    const y = 1.55 + i * 1.25;
    s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.12, w: 0.55, h: 0.55, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 }, objectName: "étape" });
    s.addText(String(i + 1), { x: 0.6, y: y + 0.12, w: 0.55, h: 0.55, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1, margin: 0, isTextBox: true });
    s.addText(e["Événement"], { x: 1.4, y, w: 3.4, h: 0.45, fontSize: 17, bold: true, color: C.text1, margin: 0, isTextBox: true });
    s.addText(e.Description.length > 95 ? e.Description.slice(0, 92) + "…" : e.Description, { x: 1.4, y: y + 0.45, w: 6.6, h: 0.6, fontSize: 13, color: C.text2, margin: 0, isTextBox: true });
  });
  const last = D.dynamic[D.dynamic.length - 1];
  card(s, 8.5, 1.5, 4.2, 5.2, { fill: HEX.lt2 });
  stat(s, 8.8, 1.6, 3.7, `${fmt(last["Énergie planifiée (Wh)"], 1)} Wh`, "planifiés après les 4 événements, budget ramené à 15 Wh");
  stat(s, 8.8, 3.6, 3.7, `${fmt(last["Énergie décalée (Wh)"], 1)} Wh`, `décalés en file d'attente (${last["Tâches en file d'attente"]} tâches) — pas économisés`, C.accent2);
}

// 10 — Rigour ----------------------------------------------------------------
{
  const s = content("Résultats", "Exact, vérifié, et rapide jusqu'à 100 tâches",
    "Exactitude contre recherche exhaustive ; passage à l'échelle sur workflows synthétiques (prix issus du dataset).");
  const sizes = [5, 10, 25, 50, 100];
  const get = (m) => sizes.map(k => { const r = D.scaling.find(x => x["Tâches"] === k && x["Méthode"] === m); return r ? r.temps_moyen_s : 0; });
  s.addChart(pres.charts.LINE, [
    { name: "MILP + règle de liste", labels: sizes.map(String), values: get("MILP + règle de liste") },
    { name: "MILP + ordonnancement exact", labels: sizes.map(String), values: get("MILP + ordonnancement exact") },
  ], { x: 0.6, y: 1.5, w: 7.4, h: 5.2, chartColors: [HEX.accent2, HEX.accent1], lineSize: 2, lineDataSymbolSize: 8,
       showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.accent6,
       showTitle: true, title: "Temps de calcul moyen (s, échelle log) selon le nombre de tâches",
       valAxisLogScaleBase: 10, ...axis });
  card(s, 8.3, 1.5, 4.4, 1.6); stat(s, 8.6, 1.5, 3.9, `${D.exact.ok} / ${D.exact.n}`, "cas identiques à la recherche exhaustive");
  card(s, 8.3, 3.3, 4.4, 1.6);
  const ok = D.scaling.filter(r => r["Méthode"].startsWith("MILP")).every(r => r.contraintes_ok.split("/")[0] === r.contraintes_ok.split("/")[1]);
  stat(s, 8.6, 3.3, 3.9, ok ? "100 %" : "—", "des plans MILP respectent toutes les contraintes (5 à 100 tâches)");
  card(s, 8.3, 5.1, 4.4, 1.6);
  stat(s, 8.6, 5.1, 3.9, "< 0,3 s", "affectation optimale + règle de liste, même à 100 tâches");
}

// 11 — Conclusion -------------------------------------------------------------
pres.addSection({ title: "Conclusion" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
  s.addText("La bonne IA pour chaque tâche", { placeholder: "title" });
  s.addText("Exact · explicable · vérifiable — démonstration en direct", { placeholder: "body" });
  s.addText([
    { text: "Limites assumées : impacts estimés (pas mesurés), capacité = benchmarks (pas une probabilité de réussite), scénario fictif, pas de coût financier dans le dataset.", options: { breakLine: true } },
  ], { x: 0.8, y: 5.4, w: 11.7, h: 1.2, fontSize: 14, color: C.background2, margin: 0, isTextBox: true });
  s.addNotes("Conclure, puis basculer sur l'application (Dashboard → Simulation dynamique).");
}

(async () => {
  const out = path.join(__dirname, "GreenMission_AI.pptx");
  await pres.writeFile({ fileName: out });
  try {
    const { applyTheme } = require(process.env.PPTX_SKILL_DIR + "/scripts/apply_theme.js");
    await applyTheme(out, THEME);
  } catch (e) { console.error("applyTheme indisponible :", e.message); }
  console.log("écrit :", out);
})();
