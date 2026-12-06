"""Assemble la vidéo de démonstration à partir de captures RÉELLES de l'application.

Il s'agit d'un diaporama muet sous-titré (pas d'une capture vidéo en continu ni
d'une narration audio) : chaque image est une capture d'écran de l'application
Streamlit exécutée localement sur le scénario synthétique NovaDocs.

Usage :  python assets/make_demo_video.py [chemin/vers/ffmpeg]
Sortie : assets/demo_greenmission.mp4
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
SHOTS = ROOT / "screenshots"
OUT = ROOT / "demo_greenmission.mp4"
W, H, BAR = 1280, 800, 96
SECONDS = 6
FONT = "C\:/Windows/Fonts/arial.ttf" if sys.platform == "win32" else "DejaVuSans"

CAPTIONS = {
    "01_dashboard": "Dashboard : plan optimal du workflow NovaDocs (10 tâches, scénario synthétique) — -93 % d'énergie vs « Always Powerful »",
    "02_dashboard_planning": "Planning optimal : chaque tâche sur le LLM le plus sobre qui respecte capacité, délais, dépendances et budget",
    "03_exploration": "Exploration : 59 926 lignes, 402 snapshots — snapshot de référence 2026-11-18 (61 modèles)",
    "04_energie_vs_longueur": "Énergie publiée selon la longueur de sortie (300 / 1000 / 1500 tokens) — points réels du dataset",
    "05_validation_interpolation": "Validation : identités physiques vérifiées et estimation testée en masquant la catégorie 1000 tokens",
    "06_workflow_builder": "Workflow Builder : tâches, priorités, délais, dépendances, budgets — import / export CSV et JSON",
    "07_parametres_optimisation": "Moteur : objectif unique, somme pondérée ou lexicographique ; mode nominal ou robuste (µ + kσ)",
    "08_resultat_optimisation": "MILP exact (SciPy / HiGHS) : statut OPTIMAL, contraintes respectées, 14,05 Wh pour un budget de 30 Wh",
    "09_explications": "Chaque affectation est expliquée : capacité vs seuil, énergie estimée, rang parmi les modèles compatibles",
    "10_front_pareto": "Front de Pareto énergie / capacité : non-domination vérifiée automatiquement",
    "11_simulation_dynamique": "Simulation : 4 événements (temps, tâche urgente, budget réduit à 15 Wh, modèle indisponible) — re-optimisé",
    "12_simulation_changements": "Tâches terminées / en cours gelées ; l'énergie reportée est « décalée, pas économisée »",
    "13_comparaison_approches": "Comparaison des 5 approches sur les mêmes tâches : Always Powerful viole le budget, le MILP le respecte",
    "14_experiences_officielles": "Expériences officielles (results/) : budgets 30 Wh, 12 Wh, 16 Wh + 40 mL",
    "15_exactitude_echelle": "Exactitude : MILP = recherche exhaustive sur 48/48 cas ; passage à l'échelle de 5 à 100 tâches",
}


def run(ffmpeg: str, *args: str) -> None:
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def card(ffmpeg: str, tmp: pathlib.Path, name: str, lines: list[str], seconds: int) -> pathlib.Path:
    out = tmp / f"{name}.mp4"
    filters = []
    for i, line in enumerate(lines):
        f = tmp / f"{name}_{i}.txt"
        f.write_text(line, encoding="utf-8")
        size = 52 if i == 0 else 28
        y = f"(h/2)-120+{i * 70}" if i else "(h/2)-200"
        filters.append(
            f"drawtext=fontfile='{FONT}':textfile='{f.as_posix().replace(':', chr(92) + ':')}':"
            f"expansion=none:fontcolor=white:fontsize={size}:x=(w-text_w)/2:y={y}")
    run(ffmpeg, "-f", "lavfi", "-i", f"color=c=0x0E7C66:s={W}x{H + BAR}:d={seconds}:r=25",
        "-vf", ",".join(filters), "-pix_fmt", "yuv420p", "-c:v", "libx264", str(out))
    return out


def segment(ffmpeg: str, tmp: pathlib.Path, img: pathlib.Path, caption: str) -> pathlib.Path:
    out = tmp / f"{img.stem}.mp4"
    txt = tmp / f"{img.stem}.txt"
    txt.write_text(caption, encoding="utf-8")
    vf = (f"scale={W}:{H}:flags=lanczos,pad={W}:{H + BAR}:0:0:color=0x12332C,"
          f"drawtext=fontfile='{FONT}':textfile='{txt.as_posix().replace(':', chr(92) + ':')}':"
          f"expansion=none:fontcolor=white:fontsize=22:x=24:y={H}+(({BAR}-text_h)/2)")
    run(ffmpeg, "-loop", "1", "-t", str(SECONDS), "-framerate", "25", "-i", str(img),
        "-vf", vf, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-r", "25", str(out))
    return out


def main() -> None:
    ffmpeg = sys.argv[1] if len(sys.argv) > 1 else shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg introuvable : passez son chemin en argument.")
    images = sorted(SHOTS.glob("*.jpg"))
    missing = [p.stem for p in images if p.stem not in CAPTIONS]
    if missing:
        sys.exit(f"Légende manquante pour : {missing}")
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        parts = [card(ffmpeg, tmp, "intro", [
            "GreenMission AI",
            "Affecter chaque tâche d'un workflow multi-agents au LLM le plus sobre",
            "Démonstration : captures réelles de l'application (diaporama muet)",
            "Données LLM : master_environmental_dataset.csv — scénario métier synthétique",
        ], 5)]
        parts += [segment(ffmpeg, tmp, img, CAPTIONS[img.stem]) for img in images]
        parts.append(card(ffmpeg, tmp, "outro", [
            "MILP exact · robuste · dynamique · explicable",
            "-93 % d'énergie sur NovaDocs à contraintes identiques",
            "Code, tests et expériences reproductibles dans le dépôt",
        ], 4))
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
        run(ffmpeg, "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
            "-movflags", "+faststart", str(OUT))
    print(f"OK : {OUT} ({OUT.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
